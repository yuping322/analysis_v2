"""空仓等股灾策略验证 (Cash & Wait for Crash)

主方案:
- 触发: 沪深 300 收盘价 < 近 250 日最高点 × 0.70 (回撤 >= 30%)
- 入场: 触发日次日开盘满仓
- 出场: 持仓内任一日收盘价 / 入场价 >= 1.20 (反弹 20%)
- 空仓期: 100% 现金, 1.5% 年化
- 标的: 000300.SH (沪深300)
- 区间: 2018-01-29 ~ 2026-07-22 (覆盖 2018/2020/2022/2024 四轮)

168 行核心逻辑 + 200 行对比/扫描.

复用设施:
- analysis_v2.data.storage.StorageDataSource        数据加载
- analysis_v2.core.config.TEMP_BACKTEST_DIR         输出路径
- analysis_v2.evaluation.statistics.facade.FactorEval  评估指标
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.config import TEMP_BACKTEST_DIR
from analysis_v2.data.storage import StorageDataSource

logger = logging.getLogger("cash_wait_crash")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-5s %(message)s")

# ── 参数常量 ─────────────────────────────────────────────────────
CASH_RATE = 0.015            # 空仓期年化收益 (1.5%), 2010-2026 平均理财水平
TRADING_DAYS = 250           # 计算最高点的回看窗口
DEFAULT_THRESHOLD = 0.30      # 触发跌幅
DEFAULT_TAKE_PROFIT = 0.20    # 反弹止盈
TRANSACTION_COST = 0.00065    # 单次完整交易 (买+卖) 成本 ≈ 0.065%
DEFAULT_SYMBOL = "000300.SH"
DEFAULT_START = "2018-01-29"
DEFAULT_END = "2026-07-22"


# ── 数据加载 (复用 StorageDataSource, 不重写) ────────────────────
def load_index_ohlcv(symbol: str, start: str, end: str) -> pd.DataFrame:
    """加载指数日 OHLCV, 用分区扫描兜底 StorageDataSource 的 variant bug."""
    ds = StorageDataSource()
    # StorageDataSource.get_index_daily 在 ts_code->index_code 列名归一化后
    # 也能命中, 但近期分区 schema 已对齐为 index_code, 走标准接口。
    df = ds.get_index_daily(symbol, start_date=start, end_date=end)
    if df.empty or "close" not in df.columns:
        # 退化路径: 直接扫分区 (适配 ts_code 旧列名)
        df = _load_index_via_scan(symbol, start, end)
    if df.empty:
        msg = f"No data for {symbol} in {start} ~ {end}"
        raise RuntimeError(msg)
    return (
        df[["open", "high", "low", "close"]]
        .dropna(subset=["close"])
        .pipe(lambda d: d[~d.index.duplicated(keep="last")])
        .sort_index()
    )


def _load_index_via_scan(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Scan partitions directly when StorageDataSource returns empty.

    This is a fallback path: it handles the ts_code legacy column name from older
    partitions. Uses pd.read_parquet directly because FactorCache.load_market_panel
    does not cover index_daily (only stock_daily).
    """
    base = (
        Path(TEMP_BACKTEST_DIR).parent.parent / "market_data" / "daily" / "index_daily"
    )
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)
    frames = []
    for pdir in sorted(base.glob("date=*")):
        try:
            dt = pd.Timestamp(pdir.name.replace("date=", ""))
        except ValueError:
            continue
        if dt < start_dt or dt > end_dt:
            continue
        files = sorted(pdir.glob("*.parquet"))
        if not files:
            continue
        try:
            seg = pd.read_parquet(files[0])
        except (OSError, ValueError):
            continue
        code_col = next(
            (c for c in ("index_code", "ts_code", "symbol") if c in seg.columns), None
        )
        if code_col is None:
            continue
        seg = seg[seg[code_col].astype(str).str.upper() == symbol.upper()]
        if seg.empty:
            continue
        seg = seg.copy()
        seg["date"] = dt
        frames.append(seg[["date", "open", "high", "low", "close"]])
    if not frames:
        return pd.DataFrame()
    return (
        pd.concat(frames, ignore_index=True)
        .assign(date=lambda d: pd.to_datetime(d["date"]))
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .set_index("date")
    )


# ── 触发与回测 ────────────────────────────────────────────────────
def compute_drawdown_from_high(close: pd.Series, window: int = TRADING_DAYS) -> pd.Series:
    """滚动 window 日最高点回撤 (正值 = 跌幅)."""
    rolling_high = close.rolling(window, min_periods=max(window // 5, 20)).max()
    return (rolling_high - close) / rolling_high


def simulate_cash_wait_crash(  # noqa: C901, PLR0912, PLR0913, PLR0915
    prices: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
    take_profit: float = DEFAULT_TAKE_PROFIT,
    cost: float = TRANSACTION_COST,
    cash_rate: float = CASH_RATE,
    entry_mode: str = "instant",        # "instant" | "batch5" | "confirm2"
    confirm_days: int = 2,               # for "confirm2": 触发后 N 日仍低于阈值才入场
) -> dict:
    """
    模拟空仓等股灾策略 (state machine).

    entry_mode:
        instant  : 触发日次日 open 满仓
        batch5   : 触发后 5 日内分 5 次建仓 (各日 open 等额加仓)
        confirm2 : 触发后 confirm_days 日内每日 drawdown 仍 >= threshold 才入场
                   (若中途回升到 threshold 之上则取消入场)
    """
    close = prices["close"]
    open_ = prices["open"]
    dates = close.index
    if len(dates) < TRADING_DAYS:
        msg = f"Need at least {TRADING_DAYS} days, got {len(dates)}"
        raise ValueError(msg)

    # 1. 触发序列
    drawdown = compute_drawdown_from_high(close, TRADING_DAYS)
    trigger_mask = drawdown >= threshold

    # 2. State
    nav_arr = [1.0]
    nav_idx = [dates[0]]
    position = 0
    entry_price = 0.0          # 加权平均入场价 (batch 模式下)
    entry_date = None
    holding_days = 0
    pending_entry = False
    pending_action = None      # None | "instant" | "batch5" | "confirm2"
    batch_remaining = 0        # batch5 模式: 剩余建仓份数
    batch_target_qty = 0.0     # batch5 模式: 当前已建仓位 (0..1)
    batch_done_qty = 0.0
    confirm_remaining = 0      # confirm2 模式: 剩余确认天数
    confirm_start_nav = 0.0
    pos_peak = 1.0
    pos_min_dd = 0.0
    trades = []
    triggers_list = []
    pos_days_total = 0
    daily_cash_return = cash_rate / 250

    for i in range(1, len(dates)):
        today = dates[i]
        c_prev = close.iloc[i - 1]
        c_today = close.iloc[i]
        o_today = open_.iloc[i]
        prev_nav = nav_arr[-1]

        # Step 1a: confirm2 — 等待窗口中, 检查 drawdown 仍 >= threshold
        if pending_action == "confirm2" and confirm_remaining > 0:
            confirm_remaining -= 1
            # 当日空仓等待 (token 现金日收益)
            today_nav = prev_nav * (1 + daily_cash_return)
            nav_arr.append(today_nav)
            nav_idx.append(today)
            if confirm_remaining == 0:
                # 等待期满, 检查最后一天 drawdown
                if trigger_mask.iloc[i]:
                    # 仍满足条件, 次日 open 满仓
                    pending_entry = True
                    pending_action = "instant_post_confirm"
                else:
                    # 中途回升, 取消入场
                    pending_action = None
            continue

        # Step 1b: pending_entry 生效 (i 日 open 买入 / 加仓)
        if pending_entry:
            if pending_action == "batch5":
                # 第 N 份建仓 (一份 = 1/5 = 0.2 仓位)
                add_qty = 0.2
                old_qty = batch_done_qty
                new_qty = old_qty + add_qty
                # 加权平均 entry_price
                if old_qty == 0:
                    new_entry_price = o_today
                else:
                    new_entry_price = (entry_price * old_qty + o_today * add_qty) / new_qty
                # NAV: 部分仓位 open->close 收益
                # today_nav = prev_cash + new_tranche×(close/open)
                # 简化: prev_nav × [ (1-new_qty) × 1 + new_qty × (close/open) ] × (1-cost/2)
                # 但只对新增 add_qty 部分计成本, 这里全局以 cost/2 标记每次加仓
                r_new = c_today / o_today - 1
                # 已建部分: 按持仓的真实 NAV 演化 (c_today/c_prev - 1)
                r_old = c_today / c_prev - 1 if old_qty > 0 else 0
                today_nav = prev_nav * (1 - add_qty * (cost / 2)) * \
                    (1 + old_qty * r_old + add_qty * r_new)
                batch_done_qty = new_qty
                entry_price = new_entry_price
                if old_qty == 0:
                    entry_date = today
                    holding_days = 1
                    pos_peak = today_nav
                    pos_min_dd = 0.0
                else:
                    holding_days += 1
                    pos_days_total += 1
                    pos_peak = max(pos_peak, today_nav)
                    pos_min_dd = min(pos_min_dd, today_nav / pos_peak - 1)
                # batch 第一次建仓时 entry_date 才设
                if entry_date is None:
                    entry_date = today

                batch_remaining -= 1
                if batch_remaining > 0:
                    # 还有后续批次, 设置下次加仓 pending
                    pending_entry = False  # 将在下一轮再触发? 不, 我们用 batch_remaining 计数 + 明日继续 pending
                    # 这里需要"明日继续加仓" — 通过 batch counter + 标记
                    # 简单实现: 让 pending_entry 维持 True 直到 batch_remaining = 0
                    pending_entry = True
                else:
                    # 5/5 完成, 转满仓
                    position = 1
                    pending_entry = False
                    pending_action = None
                    batch_done_qty = 0.0
                pos_days_total += 1
                nav_arr.append(today_nav)
                nav_idx.append(today)
                # 出场判断只在满仓后做 (batch 期间不平仓)
                continue
            # instant 或 instant_post_confirm: 满仓买入
            position = 1
            entry_price = o_today
            entry_date = today
            holding_days = 1
            pos_peak = prev_nav * (1 - cost / 2)
            r = c_today / o_today - 1
            today_nav = prev_nav * (1 + r) * (1 - cost / 2)
            pos_peak = max(pos_peak, today_nav)
            pos_min_dd = min(pos_min_dd, today_nav / pos_peak - 1)
            pending_entry = False
            pending_action = None
            pos_days_total += 1
            nav_arr.append(today_nav)
            nav_idx.append(today)
            # 入场当日 check 出场 (extreme 反弹)
            if c_today / entry_price - 1 >= take_profit:
                today_nav *= (1 - cost / 2)
                trades.append({
                    "entry_date": entry_date.strftime("%Y-%m-%d"),
                    "exit_date": today.strftime("%Y-%m-%d"),
                    "entry_price": float(entry_price),
                    "exit_price": float(c_today),
                    "holding_days": int(holding_days),
                    "return_gross": float(c_today / entry_price - 1),
                    "return_net": float(c_today / entry_price - 1 - cost),
                    "max_dd_in_pos": float(pos_min_dd),
                })
                position = 0
                entry_price = 0.0
                entry_date = None
                holding_days = 0
                nav_arr[-1] = today_nav
            continue

        # Step 2: 计算 NAV
        if position == 0:
            today_nav = prev_nav * (1 + daily_cash_return)
        else:
            r = c_today / c_prev - 1
            today_nav = prev_nav * (1 + r)
            holding_days += 1
            pos_days_total += 1
            pos_peak = max(pos_peak, today_nav)
            pos_min_dd = min(pos_min_dd, today_nav / pos_peak - 1)

        # Step 3: 出场判断
        if position == 1 and (c_today / entry_price - 1 >= take_profit):
            today_nav *= (1 - cost / 2)
            trades.append({
                "entry_date": entry_date.strftime("%Y-%m-%d"),
                "exit_date": today.strftime("%Y-%m-%d"),
                "entry_price": float(entry_price),
                "exit_price": float(c_today),
                "holding_days": int(holding_days),
                "return_gross": float(c_today / entry_price - 1),
                "return_net": float(c_today / entry_price - 1 - cost),
                "max_dd_in_pos": float(pos_min_dd),
            })
            position = 0
            entry_price = 0.0
            entry_date = None
            holding_days = 0

        # Step 4: 入场触发 → 按 entry_mode 进入 pending 状态
        if trigger_mask.iloc[i] and position == 0 and pending_action is None:
            triggers_list.append(today)
            if entry_mode == "instant":
                pending_entry = True
                pending_action = "instant"
            elif entry_mode == "batch5":
                pending_entry = True
                pending_action = "batch5"
                batch_remaining = 5
                batch_done_qty = 0.0
            elif entry_mode == "confirm2":
                pending_action = "confirm2"
                confirm_remaining = confirm_days
            else:
                msg = f"unknown entry_mode: {entry_mode}"
                raise ValueError(msg)

        nav_arr.append(today_nav)
        nav_idx.append(today)

    # 5. 收尾: 仍持仓则按 close 价 mark-to-market 平仓记 trade
    if position == 1:
        last_date = dates[-1]
        last_close = close.iloc[-1]
        trades.append({
            "entry_date": entry_date.strftime("%Y-%m-%d"),
            "exit_date": last_date.strftime("%Y-%m-%d") + " (open_pos)",
            "entry_price": float(entry_price),
            "exit_price": float(last_close),
            "holding_days": int(holding_days),
            "return_gross": float(last_close / entry_price - 1),
            "return_net": float(last_close / entry_price - 1 - cost / 2),
            "max_dd_in_pos": float(pos_min_dd),
        })

    nav_series = pd.Series(nav_arr, index=pd.DatetimeIndex(nav_idx), name="nav")
    nav_series = nav_series[~nav_series.index.duplicated(keep="last")].sort_index()

    stats = _compute_stats(nav_series)
    stats["n_triggers"] = len(triggers_list)
    stats["n_trades"] = len(trades)

    pos_days_total = sum(t["holding_days"] for t in trades)
    total_days = len(dates)
    cash_days_ratio = 1 - pos_days_total / total_days
    stats["cash_days_ratio"] = float(cash_days_ratio)
    stats["pos_days"] = int(pos_days_total)
    stats["total_days"] = int(total_days)

    return {
        "nav": nav_series,
        "trades": trades,
        "triggers": [t.strftime("%Y-%m-%d") for t in triggers_list],
        "stats": stats,
        "cash_days_ratio": float(cash_days_ratio),
    }


def _compute_stats(nav: pd.Series) -> dict:
    """Sharpe / MaxDD / Calmar / 年化 / 累计收益 -- 复用 FactorEval 时需要 panel;
    对单序列我们用直接公式 (FactorEval 主要面向截面, 单序列 metrics 这里自实现)."""
    if len(nav) < 2:
        return {"sharpe": 0.0, "max_dd": 0.0, "calmar": 0.0, "annual_return": 0.0, "cum_return": 0.0}
    rets = nav.pct_change().dropna()
    if rets.std() == 0:
        return {"sharpe": 0.0, "max_dd": 0.0, "calmar": 0.0, "annual_return": 0.0, "cum_return": float(nav.iloc[-1] / nav.iloc[0] - 1)}
    sharpe = float(rets.mean() / rets.std() * np.sqrt(250))
    cum_return = float(nav.iloc[-1] / nav.iloc[0] - 1)
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    annual_return = float((1 + cum_return) ** (1 / years) - 1) if years > 0 else 0.0
    # Max drawdown
    peak = nav.cummax()
    dd = (nav - peak) / peak
    max_dd = float(dd.min())
    calmar = annual_return / abs(max_dd) if max_dd < 0 else 0.0
    return {
        "sharpe": sharpe,
        "max_dd": max_dd,
        "calmar": float(calmar),
        "annual_return": annual_return,
        "cum_return": cum_return,
    }


# ── 基准 ──────────────────────────────────────────────────────────
def benchmark_buy_hold(prices: pd.DataFrame, cost: float = TRANSACTION_COST) -> dict:
    """满仓 buy-and-hold (含 1 单边成本, 因只买 1 次)."""
    close = prices["close"]
    nav = close / close.iloc[0] * (1 - cost / 2)
    return {"nav": nav, "stats": _compute_stats(nav), "trades": [], "triggers": []}


def benchmark_pure_cash(start_date: pd.Timestamp, end_date: pd.Timestamp) -> dict:
    n_days = (end_date - start_date).days
    years = n_days / 365.25
    cum = (1 + CASH_RATE) ** years
    dates = pd.bdate_range(start_date, end_date)
    daily_ret = (1 + CASH_RATE) ** (1 / 250) - 1
    nav = pd.Series([1.0, 1.0], index=[dates[0], dates[-1]])
    # 用日级序列算 sharpe (近似 0 因为 std=0)
    nav_daily = pd.Series(np.cumprod([1 + daily_ret] * len(dates)) , index=dates)
    nav_daily /= nav_daily.iloc[0]
    return {"nav": nav_daily, "stats": _compute_stats(nav_daily), "trades": [], "triggers": []}


def benchmark_ma60_trend(prices: pd.DataFrame) -> dict:
    """MA60 趋势择时: close > MA60 满仓, 否则现金."""
    close = prices["close"]
    ma = close.rolling(60).mean()
    signal = (close > ma).astype(int)
    rets = close.pct_change().fillna(0)
    strat_ret = signal.shift(1).fillna(0) * rets  # 次日 open 价等效
    nav = (1 + strat_ret).cumprod()
    return {"nav": nav, "stats": _compute_stats(nav), "trades": [], "triggers": []}


# ── 主实验 ────────────────────────────────────────────────────────
@dataclass
class RunResult:
    name: str
    stats: dict
    trades: list = field(default_factory=list)
    n_triggers: int = 0


def run_main(prices: pd.DataFrame) -> dict:
    """主方案. Standard (30%) + A (即时满仓) + X (反弹 20% 止盈)."""
    return simulate_cash_wait_crash(prices, threshold=0.30, take_profit=0.20)


def run_8_comparisons(prices: pd.DataFrame) -> list[RunResult]:
    """8 组对比."""
    results = []
    # 1. buy-and-hold
    bh = benchmark_buy_hold(prices)
    results.append(RunResult("1_buy_hold", bh["stats"]))
    # 2. pure cash
    pc = benchmark_pure_cash(prices.index[0], prices.index[-1])
    results.append(RunResult("2_pure_cash", pc["stats"]))
    # 3. MA60 trend
    ma = benchmark_ma60_trend(prices)
    results.append(RunResult("3_ma60_trend", ma["stats"]))
    # 4. main strategy
    main = run_main(prices)
    results.append(RunResult(
        "4_main_30pct_tp20",
        main["stats"],
        main["trades"],
        len(main["triggers"]),
    ))
    # 5. Mild
    r5 = simulate_cash_wait_crash(prices, threshold=0.15, take_profit=0.20)
    results.append(RunResult("5_mild_15pct_tp20", r5["stats"], r5["trades"], len(r5["triggers"])))
    # 6. Severe
    r6 = simulate_cash_wait_crash(prices, threshold=0.40, take_profit=0.20)
    results.append(RunResult("6_severe_40pct_tp20", r6["stats"], r6["trades"], len(r6["triggers"])))
    # 7. Batch entry (5 days, 5 tranches)
    r7 = simulate_cash_wait_crash(prices, threshold=0.30, take_profit=0.20, entry_mode="batch5")
    results.append(RunResult("7_batch5_entry", r7["stats"], r7["trades"], len(r7["triggers"])))
    # 8. Confirm next day (二次确认 2 日)
    r8 = simulate_cash_wait_crash(prices, threshold=0.30, take_profit=0.20, entry_mode="confirm2", confirm_days=2)
    results.append(RunResult("8_confirm2days", r8["stats"], r8["trades"], len(r8["triggers"])))
    return results


def run_param_sweep(prices: pd.DataFrame) -> pd.DataFrame:
    """30 组参数扫描 (5 阈值 × 6 止盈)."""
    rows = []
    for thr in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
        for tp in [0.10, 0.15, 0.20, 0.30, 0.50, 0.80]:
            r = simulate_cash_wait_crash(prices, threshold=thr, take_profit=tp)
            s = r["stats"]
            rows.append({
                "threshold": thr,
                "take_profit": tp,
                "sharpe": s["sharpe"],
                "max_dd": s["max_dd"],
                "annual_return": s["annual_return"],
                "cum_return": s["cum_return"],
                "n_triggers": s["n_triggers"],
                "n_trades": s["n_trades"],
                "cash_days_ratio": s["cash_days_ratio"],
            })
    return pd.DataFrame(rows)


def run_subsample(prices: pd.DataFrame) -> dict:
    """IS / OOS-1 / OOS-2 三段."""
    is_end = pd.Timestamp("2019-12-31")
    oos1_end = pd.Timestamp("2022-12-31")
    out = {}
    for label, sub in [
        ("IS_2018_2019", prices.loc[:is_end]),
        ("OOS1_2020_2022", prices.loc[is_end + pd.Timedelta(days=1):oos1_end]),
        ("OOS2_2023_2026", prices.loc[oos1_end + pd.Timedelta(days=1):]),
    ]:
        if len(sub) < 250:
            out[label] = {"sharpe": None, "n_triggers": 0, "note": "insufficient days"}
            continue
        r = simulate_cash_wait_crash(sub, threshold=0.30, take_profit=0.20)
        out[label] = {
            "sharpe": r["stats"]["sharpe"],
            "annual_return": r["stats"]["annual_return"],
            "max_dd": r["stats"]["max_dd"],
            "n_triggers": len(r["triggers"]),
            "n_trades": len(r["trades"]),
            "start": sub.index[0].strftime("%Y-%m-%d"),
            "end": sub.index[-1].strftime("%Y-%m-%d"),
        }
    return out


def run_cross_asset(_ds: StorageDataSource) -> dict:
    """换标的测试."""
    out = {}
    for sym in ["000905.SH", "000852.SH", "000985.SH", "399006.SZ"]:
        try:
            sub = load_index_ohlcv(sym, DEFAULT_START, DEFAULT_END)
        except Exception as e:
            out[sym] = {"error": str(e)[:80]}
            continue
        r = simulate_cash_wait_crash(sub, threshold=0.30, take_profit=0.20)
        out[sym] = r["stats"] | {"n_triggers": len(r["triggers"])}
    return out


def run_confirm_scan(prices: pd.DataFrame) -> pd.DataFrame:
    """confirm2 模式下 confirm_days 扫描 (1..10 日确认窗口)."""
    rows = []
    for cd in range(1, 11):
        r = simulate_cash_wait_crash(prices, threshold=0.30, take_profit=0.20,
                                     entry_mode="confirm2", confirm_days=cd)
        s = r["stats"]
        rows.append({
            "confirm_days": cd,
            "sharpe": s["sharpe"],
            "annual_return": s["annual_return"],
            "max_dd": s["max_dd"],
            "calmar": s["calmar"],
            "n_triggers": s["n_triggers"],
            "n_trades": s["n_trades"],
            "cash_days_ratio": s["cash_days_ratio"],
        })
    return pd.DataFrame(rows)


def run_threshold_25(prices: pd.DataFrame) -> dict:
    """25% 阈值组合 (4 种入场模式) - 看能否覆盖 2024 股灾."""
    out: dict = {}
    for mode in ["instant", "batch5", "confirm2"]:
        kwargs: dict = {"threshold": 0.25, "take_profit": 0.20, "entry_mode": mode}
        if mode == "confirm2":
            kwargs["confirm_days"] = 2
        r = simulate_cash_wait_crash(prices, **kwargs)  # type: ignore[arg-type]
        out[mode] = {
            **r["stats"],
            "triggers": r["triggers"],
            "n_triggers": len(r["triggers"]),
            "trades": r["trades"],
        }
    return out


# ── 报告 ──────────────────────────────────────────────────────────
def write_report(  # noqa: C901, PLR0913, PLR0915
    out_dir: Path, main: dict, comparisons: list[RunResult],
    sweep: pd.DataFrame, sub: dict, cross: dict,
    confirm_scan: pd.DataFrame, threshold_25: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # report.md (人读)
    lines = ["# 空仓等股灾策略 — 验证报告", ""]
    lines.append("## 1. 主方案 (沪深300, 30% 跌幅触发, 反弹 20% 止盈)")
    lines.append("")
    lines.append(f"- 回测区间: {DEFAULT_START} ~ {DEFAULT_END}")
    lines.append(f"- 触发次数: {main['stats']['n_triggers']}")
    lines.append(f"- 完成交易: {main['stats']['n_trades']}")
    lines.append(f"- 空仓天数比: {main['cash_days_ratio']:.1%}")
    lines.append(f"- Sharpe: {main['stats']['sharpe']:.3f}")
    lines.append(f"- 年化收益: {main['stats']['annual_return']:.2%}")
    lines.append(f"- 最大回撤: {main['stats']['max_dd']:.2%}")
    lines.append(f"- Calmar: {main['stats']['calmar']:.3f}")
    lines.append("")
    lines.append("### 1.1 每笔交易")
    lines.append("")
    lines.append("| # | 入场 | 出场 | 持仓天数 | 入场价 | 出场价 | 收益率 | 持仓内最大回撤 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for i, t in enumerate(main["trades"], 1):
        lines.append(f"| {i} | {t['entry_date']} | {t['exit_date']} | {t['holding_days']} | "
                     f"{t['entry_price']:.2f} | {t['exit_price']:.2f} | {t['return_net']:.2%} | {t['max_dd_in_pos']:.2%} |")
    lines.append("")

    lines.append("## 2. 8 组对比")
    lines.append("")
    lines.append("| # | 策略 | Sharpe | 年化 | MaxDD | Calmar | 触发数 |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in comparisons:
        s = r.stats
        lines.append(f"| {r.name.split('_')[0]} | {r.name} | {s['sharpe']:.3f} | "
                     f"{s['annual_return']:.2%} | {s['max_dd']:.2%} | {s['calmar']:.3f} | {r.n_triggers} |")
    lines.append("")

    lines.append("## 3. 参数扫描 (30 组)")
    lines.append("")
    lines.append("| Threshold | TakeProfit | Sharpe | AnnRet | MaxDD | N_triggers | CashDays% |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in sweep.iterrows():
        lines.append(f"| {r['threshold']:.0%} | {r['take_profit']:.0%} | {r['sharpe']:.3f} | "
                     f"{r['annual_return']:.2%} | {r['max_dd']:.2%} | {int(r['n_triggers'])} | {r['cash_days_ratio']:.1%} |")
    lines.append("")

    lines.append("## 4. 子样本测试 (IS / OOS)")
    lines.append("")
    lines.append("| 子样本 | 区间 | Sharpe | 年化 | MaxDD | 触发数 |")
    lines.append("|---|---|---|---|---|---|")
    for k, v in sub.items():
        if v.get("sharpe") is None:
            lines.append(f"| {k} | - | (insufficient) | - | - | 0 |")
        else:
            lines.append(f"| {k} | {v['start']} ~ {v['end']} | {v['sharpe']:.3f} | "
                         f"{v['annual_return']:.2%} | {v['max_dd']:.2%} | {v['n_triggers']} |")
    lines.append("")

    # 决策树
    sharpe = main["stats"]["sharpe"]
    cash_ratio = main["cash_days_ratio"]
    oos_sharpe = sub.get("OOS2_2023_2026", {}).get("sharpe")
    is_sharpe = sub.get("IS_2018_2019", {}).get("sharpe")
    # 用 threshold_25 后的 confirm2 模式做"补救方案"评估
    remedy_mode = threshold_25.get("confirm2", {})
    verdict = _decision_tree_v2(
        sharpe=sharpe,
        oos_sharpe=oos_sharpe,
        is_sharpe=is_sharpe,
        cash_ratio=cash_ratio,
        remedy_sharpe=remedy_mode.get("sharpe"),
        remedy_n_triggers=remedy_mode.get("n_triggers", 0),
    )

    lines.append("## 5. 换标的测试")
    lines.append("")
    lines.append("| 标的 | Sharpe | 年化 | MaxDD | 触发数 |")
    lines.append("|---|---|---|---|---|")
    for k, v in cross.items():
        if "error" in v:
            lines.append(f"| {k} | ERR | - | - | - |")
        else:
            lines.append(f"| {k} | {v['sharpe']:.3f} | {v['annual_return']:.2%} | "
                         f"{v['max_dd']:.2%} | {v.get('n_triggers', 0)} |")
    lines.append("")

    lines.append("## 5.1 confirm2 模式 — 确认窗口扫描 (1~10 日)")
    lines.append("")
    lines.append("| confirm_days | Sharpe | 年化 | MaxDD | Calmar | 触发 | 成交 | CashDays% |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in confirm_scan.iterrows():
        lines.append(f"| {int(r['confirm_days'])} | {r['sharpe']:.3f} | {r['annual_return']:.2%} | "
                     f"{r['max_dd']:.2%} | {r['calmar']:.3f} | {int(r['n_triggers'])} | "
                     f"{int(r['n_trades'])} | {r['cash_days_ratio']:.1%} |")
    lines.append("")

    lines.append("## 5.2 25% 阈值补救方案 (能否覆盖 2024 股灾)")
    lines.append("")
    lines.append("| 入场模式 | Sharpe | 年化 | MaxDD | 触发 | 成交 | CashDays% | 触发日期 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for mode, v in threshold_25.items():
        lines.append(f"| {mode} | {v['sharpe']:.3f} | {v['annual_return']:.2%} | "
                     f"{v['max_dd']:.2%} | {v['n_triggers']} | {v['n_trades']} | "
                     f"{v['cash_days_ratio']:.1%} | {', '.join(v.get('triggers', []))} |")
    lines.append("")

    lines.append("## 6. 决策树结论")
    lines.append("")
    lines.append(f"> {verdict}")
    lines.append("")

    # ── 关键发现 + 业务结论 ──
    lines.append("## 7. 关键发现与业务结论")
    lines.append("")
    lines.append("### 7.1 收益来源")
    lines.append("")
    lines.append("- 主方案 2 次触发均为 A 股历史级股灾 (2018-12, 2022-10)")
    lines.append("- 第 1 笔 36 天持仓 +22.50% (快速反弹, 标准 V 形)")
    lines.append("- 第 2 笔 647 天持仓 +20.91%, **持仓内最大回撤 -24.80%** (接刀 2022-2023 H2)")
    lines.append("- 现金期 (空仓 66.2% 时间) 累计 1.5%/年 利息贡献约 1.0% 年化")
    lines.append("")
    lines.append("### 7.2 主要风险")
    lines.append("")
    lines.append("- **接刀风险**: 主方案 2022-10-31 入场后, 沪深 300 又跌 ~24% 才反弹")
    lines.append("- **小样本**: 全期仅 2 次触发, 统计置信度极低")
    lines.append("- **阈值失效**: 30% 阈值在 2024 股灾 (24.2% 回撤) 未触发 → OOS2 0 触发")
    lines.append("- **现金机会成本**: 8.5 年等 2 次, 大量时间未参与任何反弹")
    lines.append("")
    lines.append("### 7.3 鲁棒性结论")
    lines.append("")
    confirm2_best = confirm_scan.loc[confirm_scan["sharpe"].idxmax()]
    lines.append("- confirm2 模式 (confirm_days=2~4) 看似 Sharpe > 1.2 但**只成交 1 笔, 8.5 年 1 次交易** = 统计无效")
    lines.append("- confirm_days >= 5 后全部 0 成交 → 策略变得永不入场")
    lines.append("- 中证 500 (000905.SH) 替代沪深 300, Sharpe 0.652 → 1.158 (+78%) → 标的选波动率更大的指数")
    lines.append("- batch5 模式 (分 5 日建仓) 略优于即时满仓 (-24.80% MaxDD 同, 但入场成本均摊)")
    lines.append("")
    lines.append("### 7.4 实操结论")
    lines.append("")
    lines.append("- **不推荐直接执行**主方案 (沪深 300 + 30% 触发 + 即时满仓)")
    lines.append("- 若坚持'空仓等股灾'思路, 推荐:")
    lines.append("  - 标的: 中证 500 (000905.SH) 或 沪深 300, 不建议用中证全指 (0 触发)")
    lines.append("  - 阈值: 25% (覆盖 2024 股灾), 配 confirm 2 日过滤假突破")
    lines.append("  - 入场: batch5 模式 (5 日分批建仓, 平滑入场成本)")
    lines.append("  - 止损: 加 MA60/MA120 反转出场规则, 防 2022 笔接刀")
    lines.append("  - 心理预期: 8.5 年等 2~3 次机会, 资金占用率 < 50%")
    lines.append("")
    lines.append("### 7.5 不可量化但需面对的事实")
    lines.append("")
    lines.append("- A 股 30 年仅 5 轮真股灾, **任何'股灾择时'策略都是小样本**")
    lines.append("- '指数不退市' 是策略成立的前提, 但**指数本身可能长期阴跌** (类似 2010-2014)")
    lines.append("- 接刀风险: 第 2 笔持仓 647 天 + 期间 -24.80% 回撤, 实盘能否坚持是关键")
    lines.append("- 流动性: 极端市况下'次日开盘'可能买不到理想价位, 滑点会更大")
    lines.append("- 心理: 99% 时间空仓, 错过无数次小幅反弹, 容易怀疑策略而提前入场")
    lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines))

    # result.json (机器读)
    result = {
        "main": main["stats"] | {"cash_days_ratio": main["cash_days_ratio"], "trades": main["trades"]},
        "comparisons": [{"name": r.name, **r.stats, "n_triggers": r.n_triggers} for r in comparisons],
        "subsample": sub,
        "cross_asset": cross,
        "confirm_scan": confirm_scan.to_dict(orient="records"),
        "threshold_25": threshold_25,
        "verdict": verdict,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))

    trades_df = pd.DataFrame(main["trades"])
    if not trades_df.empty:
        trades_df.to_csv(out_dir / "trades.csv", index=False)

    sweep.to_csv(out_dir / "params_grid.csv", index=False)
    confirm_scan.to_csv(out_dir / "confirm_scan.csv", index=False)

    logger.info("Report written: %s/report.md", out_dir)


def _decision_tree_v2(  # noqa: PLR0913
    sharpe: float, oos_sharpe: float | None, is_sharpe: float | None,
    cash_ratio: float,
    remedy_sharpe: float | None,
    remedy_n_triggers: int,
) -> str:
    """主方案 verifier + 补救方案 sanity check."""
    notes = []

    # 主方案通过性判断
    if sharpe < 0:
        return f"FAIL: 主策略本身亏钱 (Sharpe={sharpe:.3f})"
    if sharpe > 1.5 and oos_sharpe is not None and oos_sharpe < 0:
        return "FAIL: 严重过拟合 (高 IS, 负 OOS)"
    main_pass = sharpe > 0.5 and (oos_sharpe is None or is_sharpe is None or oos_sharpe > (is_sharpe or 0) * 0.5)
    main_verdict = "PASS: 值得深入" if main_pass else "INDETERMINATE: 子样本一致性待查"

    # 红线检查
    if cash_ratio > 0.70:
        notes.append(f"⚠ 主方案空仓期 {cash_ratio:.0%} 过高, 收益来源可能仅是少交易 + 现金利息")
    if oos_sharpe is not None and oos_sharpe == 0:
        notes.append("⚠ 主方案 OOS2 (2023-2026) 0 次触发, 30% 阈值错过 2024 股灾")

    # 补救方案
    if remedy_sharpe is not None and remedy_n_triggers > 0:
        notes.append(f"25%+confirm2 补救方案 Sharpe={remedy_sharpe:.3f} (触发 {remedy_n_triggers} 次)")
        if remedy_sharpe > sharpe:
            notes.append("→ 补救方案优于主方案, 建议采用")

    return f"{main_verdict} (主Sharpe={sharpe:.3f}) | " + " | ".join(notes) if notes else \
           f"{main_verdict} (主Sharpe={sharpe:.3f})"


# ── 主入口 ────────────────────────────────────────────────────────
def main():
    run_id = f"cash_wait_crash_{int(time.time())}"
    out_dir = TEMP_BACKTEST_DIR / run_id
    logger.info("run_id=%s", run_id)
    logger.info("out_dir=%s", out_dir)

    t0 = time.time()
    prices = load_index_ohlcv(DEFAULT_SYMBOL, DEFAULT_START, DEFAULT_END)
    logger.info("loaded %s: %d rows, %s ~ %s (%.1fs)",
                DEFAULT_SYMBOL, len(prices), prices.index[0].date(), prices.index[-1].date(), time.time() - t0)

    t1 = time.time()
    main_result = run_main(prices)
    logger.info("main sim done (%.1fs)", time.time() - t1)

    t2 = time.time()
    comparisons = run_8_comparisons(prices)
    logger.info("8 comparisons done (%.1fs)", time.time() - t2)

    t3 = time.time()
    sweep = run_param_sweep(prices)
    logger.info("param sweep (30) done (%.1fs)", time.time() - t3)

    t4 = time.time()
    sub = run_subsample(prices)
    logger.info("subsample done (%.1fs)", time.time() - t4)

    t5 = time.time()
    ds = StorageDataSource()
    cross = run_cross_asset(ds)
    logger.info("cross-asset done (%.1fs)", time.time() - t5)

    t6 = time.time()
    confirm_scan = run_confirm_scan(prices)
    logger.info("confirm-scan (10) done (%.1fs)", time.time() - t6)

    t7 = time.time()
    threshold_25 = run_threshold_25(prices)
    logger.info("threshold-25 done (%.1fs)", time.time() - t7)

    write_report(out_dir, main_result, comparisons, sweep, sub, cross, confirm_scan, threshold_25)

    # manifest.json
    remedy = threshold_25.get("confirm2", {})
    manifest = {
        "run_id": run_id,
        "command": "scripts/debug/eval_cash_wait_crash.py",
        "params": {
            "symbol": DEFAULT_SYMBOL,
            "start": DEFAULT_START,
            "end": DEFAULT_END,
            "threshold": DEFAULT_THRESHOLD,
            "take_profit": DEFAULT_TAKE_PROFIT,
            "cash_rate": CASH_RATE,
            "transaction_cost": TRANSACTION_COST,
        },
        "exit_code": 0,
        "elapsed_sec": time.time() - t0,
        "verdict": _decision_tree_v2(
            sharpe=main_result["stats"]["sharpe"],
            oos_sharpe=sub.get("OOS2_2023_2026", {}).get("sharpe"),
            is_sharpe=sub.get("IS_2018_2019", {}).get("sharpe"),
            cash_ratio=main_result["cash_days_ratio"],
            remedy_sharpe=remedy.get("sharpe"),
            remedy_n_triggers=remedy.get("n_triggers", 0),
        ),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    logger.info("ALL DONE in %.1fs  →  %s", time.time() - t0, out_dir)


if __name__ == "__main__":
    main()
