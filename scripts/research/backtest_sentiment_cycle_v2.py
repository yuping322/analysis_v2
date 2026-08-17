"""S2 封板质量 + S1 溢价率择时 — 可信回测 v2.

修正点:
1. 正确复利: capital *= (1 + invest_ratio * daily_portfolio_ret)
2. 可买度模型: T+1开盘>7%视为秒板/一字板, T日收盘买不到, 参与率0%
3. 资金体量: 起始100万, 单只最低5万仓位 (不够则跳过)
4. Q分位扫描 (Q3/Q4/Q5) 和 invest_ratio 扫描
5. Sharpe = mean/std * sqrt(252) (年化Sharpe)
6. 单只涨停股波动率限制(过滤异常数据)

输出: data_cache/temp/research/s2_s1_backtest_v2_<ts>/
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJ = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
os.chdir(PROJ)
sys.path.insert(0, str(PROJ))

DAILY_DIR = PROJ / "data_cache/market_data/daily/stock_daily"
LUP_PATH = PROJ / "data_cache/market_data/limit_up_pool_tushare/limit_up_all.parquet"

logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S"
)
log = logging.getLogger("bt_v2")


# ── 数据加载与封板质量 ──────────────────────────────────────────────────────


def seal_quality(row: pd.Series) -> float:
    """S2 封板质量分数 (fd/fmv × time_score × open_score)."""
    fd = float(row["fd_amount"]) if pd.notna(row["fd_amount"]) else 0.0
    fmv = float(row["float_mv"]) if pd.notna(row["float_mv"]) else float("nan")
    ft = row.get("first_time")
    ot = row.get("open_times", 0)
    if fmv <= 0 or fd <= 0:
        return 0.0
    ratio = fd / fmv
    # 解析封板时间 first_time=HHMMSS (例如 100321 = 10:03:21)
    if ft is not None and not pd.isna(ft):
        try:
            s = str(int(ft)).zfill(6)
            hh, mm = int(s[:2]), int(s[2:4])
            if hh < 9 or hh > 15 or mm > 59:
                ts = 1.0 if hh == 0 and mm == 0 else 0.5
            else:
                # 距 09:30 的分钟数 (4小时窗口衰减)
                delta_min = max(0, (hh - 9) * 60 + mm - 30)
                ts = max(0.0, 1.0 - delta_min / 240.0)
        except Exception:
            ts = 0.5
    else:
        ts = 0.5
    # 开板次数惩罚 (1次开板已经显著降低质量)
    open_score = max(0.0, 1.0 - min(ot, 1) / 3.0) if not pd.isna(ot) else 0.8
    return float(ratio * ts * open_score)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """加载涨停池 + 日线数据, 返回 (lup, daily)."""
    con = duckdb.connect()
    lup = con.sql(f"""
        SELECT STRPTIME(trade_date, '%Y%m%d')::DATE as d, ts_code, fd_amount, float_mv,
               first_time, open_times, pct_chg
        FROM '{LUP_PATH}'
    """).fetchdf()
    lup["d"] = pd.to_datetime(lup["d"])
    lup["sq"] = lup.apply(seal_quality, axis=1)
    lup["code"] = lup["ts_code"].str.extract(r"^(\d+)")[0]

    daily = con.sql(f"""
        SELECT symbol, date::DATE as d, close, open, high, low
        FROM read_parquet('{DAILY_DIR}/*/data.parquet',
            union_by_name=true, hive_partitioning=true)
    """).fetchdf()
    daily["d"] = pd.to_datetime(daily["d"])
    daily["code"] = daily["symbol"].str.extract(r"^(\d+)")[0]
    daily = daily.sort_values(["code", "d"]).reset_index(drop=True)
    # T+1日开盘 (用于卖出)
    daily["open_next"] = daily.groupby("code")["open"].shift(-1)
    # T+1日收益 (T日收盘买入, T+1开盘卖出)
    daily["ret_open_sell"] = daily["open_next"] / daily["close"] - 1.0
    # T+1日高开幅度 (用于判定一字板/秒板)
    daily["gap_open_pct"] = (daily["open_next"] - daily["close"]) / daily["close"]
    con.close()
    return lup, daily


# ── 回测引擎 ────────────────────────────────────────────────────────────────


@dataclass
class BacktestConfig:
    """回测配置."""

    invest_ratio: float = 0.10  # 单日投入资金比例 (10%)
    quantile: int = 5  # 选Q5 (前20%)
    buy_threshold: float = 0.07  # T+1日高开>7%视为秒板型, T日买不到
    participation_decay: float = 0.5  # 0~1, 高开越高参与率越低
    slippage_buy: float = 0.001  # 买入滑点 0.1%
    commission: float = 0.0003  # 佣金 0.03%
    stamp: float = 0.001  # 印花税 0.1% (卖出)
    initial_capital: float = 1_000_000  # 起始资金 100万
    min_position_capital: float = 50_000  # 单只最低仓位 5万
    s1_filter: str = "none"  # none / bullish / bullish_neutral


@dataclass
class BacktestResult:
    """回测结果."""

    label: str
    n_days: int
    n_trades: int
    total_return: float
    annual_return: float
    volatility: float
    sharpe: float
    calmar: float
    max_drawdown: float
    win_rate: float
    monthly_win_rate: float
    avg_holdings: float
    avg_position_used: float  # 实际仓位 (扣除未买到的)
    avg_daily_ret: float  # 组合日收益 (相对总资金)
    avg_stock_ret: float  # 单只涨停股平均次日收益 (参与率加权)
    buy_failure_rate: float  # 买入失败率 (Q5中买不到比例)
    final_capital: float
    config: dict = field(default_factory=dict)


def run_backtest(
    lup: pd.DataFrame,
    daily: pd.DataFrame,
    s1_signal: pd.Series | None,
    cfg: BacktestConfig,
    label: str,
) -> BacktestResult | None:
    """运行单次回测.

    s1_signal: pd.Series(index=date, values: 'bullish'/'neutral'/'bearish'/None)
               cfg.s1_filter 决定过滤模式.
    """
    # 合并
    merged = lup.merge(
        daily[["code", "d", "open_next", "close", "ret_open_sell", "gap_open_pct"]],
        on=["code", "d"],
        how="inner",
    )
    # 过滤异常收益 ([-21%, 21%] 区间, 涨停限制 10%/20%)
    merged = merged[merged["ret_open_sell"].between(-0.21, 0.21)]
    merged = merged[merged["gap_open_pct"].between(-0.21, 0.21)]
    merged = merged.sort_values(["d", "sq"], ascending=[True, False]).reset_index(
        drop=True
    )

    # S1 择时过滤
    if cfg.s1_filter != "none" and s1_signal is not None:
        if cfg.s1_filter == "bullish":
            valid_dates = s1_signal[s1_signal == "bullish"].index
        elif cfg.s1_filter == "bullish_neutral":
            valid_dates = s1_signal[s1_signal.isin(["bullish", "neutral"])].index
        else:
            valid_dates = s1_signal.index
        merged = merged[merged["d"].isin(valid_dates)]

    # 单边成本
    buy_cost = cfg.slippage_buy + cfg.commission  # 买入成本
    sell_cost = cfg.commission + cfg.stamp  # 卖出成本

    capital = cfg.initial_capital
    daily_rets = []  # 每日组合收益 (相对总资金)
    daily_holdings = []
    daily_buy_failures = []
    daily_position_used = []
    daily_stock_rets = []  # 单只涨停股次日净收益 (参与率加权后)

    for _d, grp in merged.groupby("d"):
        n_total = len(grp)
        if n_total < 10:
            continue

        # 选 Q{quantile} (前 1/quantile 的最高 sq 股票)
        n_q = max(1, n_total // cfg.quantile)
        top = grp.head(n_q).copy()

        # 可买度模型: T+1高开>buy_threshold 的股票视为秒板, T日买不到
        # 中间区间线性衰减参与率
        def participation(gap: float) -> float:
            if pd.isna(gap):
                return 0.0
            if gap >= cfg.buy_threshold:
                return 0.0
            if gap <= 0:
                return 1.0  # 平开或低开, 一定能买到
            # 0 ~ buy_threshold 线性衰减
            return 1.0 - (gap / cfg.buy_threshold) * cfg.participation_decay

        top["participation"] = top["gap_open_pct"].apply(participation)
        # 过滤完全买不到的股票
        top = top[top["participation"] > 0]
        if len(top) == 0:
            continue

        # 资金分配: 单日总仓位 = invest_ratio, 等权按参与率加权分配
        # 实际买入 = invest_ratio * participation
        # 单只使用资金 = capital * invest_ratio * participation_i / sum(participation)
        total_part = top["participation"].sum()
        if total_part == 0:
            continue

        # 单只目标仓位
        per_stock_target = (
            capital * cfg.invest_ratio * top["participation"] / total_part
        )
        # 资金体量限制: 单只最低 min_position_capital
        eligible = per_stock_target >= cfg.min_position_capital
        if not eligible.any():
            # 资金不够买最低仓位, 跳过这天
            daily_rets.append(0.0)
            daily_holdings.append(0)
            daily_buy_failures.append(1.0)
            daily_position_used.append(0.0)
            continue

        top = top[eligible].copy()
        # 重新分配
        total_part = top["participation"].sum()
        per_stock_capital = (
            capital * cfg.invest_ratio * top["participation"] / total_part
        )

        # 实际总仓位占比 (考虑参与率)
        actual_position = (per_stock_capital.sum()) / capital

        # 单只涨停股净收益 (T日close买, T+1开盘卖, 扣成本)
        # ret = open_next / close - 1 - buy_cost - sell_cost
        per_stock_ret = top["ret_open_sell"].values - (buy_cost + sell_cost)

        # 组合日收益 (相对总资金) = sum( per_stock_capital/capital * per_stock_ret )
        portfolio_ret = float(
            (per_stock_capital.values / capital * per_stock_ret).sum()
        )

        capital *= 1.0 + portfolio_ret
        daily_rets.append(portfolio_ret)
        daily_holdings.append(len(top))
        # 买入失败率 = (n_total//quantile - len(top)) / (n_total//quantile)
        original_q = n_total // cfg.quantile
        daily_buy_failures.append((original_q - len(top)) / max(original_q, 1))
        daily_position_used.append(actual_position)
        # 加权平均单只涨停股收益
        weights = top["participation"].values / total_part
        weighted_stock_ret = float((per_stock_ret * weights).sum())
        daily_stock_rets.append(weighted_stock_ret)

    if len(daily_rets) < 30:
        return None

    rets = np.array(daily_rets)
    n_days = len(rets)
    n_trades = int((np.abs(rets) > 1e-9).sum())

    # 总收益
    total_return = capital / cfg.initial_capital - 1.0
    # 年化 (按252天)
    years = n_days / 252.0
    annual_return = (1.0 + total_return) ** (1.0 / years) - 1.0 if years > 0 else 0.0
    # 波动率 (年化)
    vol = rets.std() * np.sqrt(252)
    sharpe = annual_return / vol if vol > 0 else 0.0
    # 回撤
    cum = np.cumprod(1 + rets)
    running_max = np.maximum.accumulate(cum)
    drawdown = (cum - running_max) / running_max
    max_dd = float(drawdown.min())
    calmar = annual_return / abs(max_dd) if max_dd != 0 else 0.0
    # 胜率
    win_rate = float((rets > 0).mean())
    # 月度胜率
    rets_df = pd.DataFrame({"ret": rets})
    # 用累积假设 (n_days/252 已经用), 月度等价于 21 个交易日一组
    monthly = rets_df["ret"].rolling(21).sum().dropna()
    monthly_win = float((monthly > 0).mean()) if len(monthly) > 0 else 0.0

    return BacktestResult(
        label=label,
        n_days=n_days,
        n_trades=n_trades,
        total_return=total_return,
        annual_return=annual_return,
        volatility=vol,
        sharpe=sharpe,
        calmar=calmar,
        max_drawdown=max_dd,
        win_rate=win_rate,
        monthly_win_rate=monthly_win,
        avg_holdings=float(np.mean(daily_holdings)),
        avg_position_used=float(np.mean(daily_position_used)),
        avg_daily_ret=float(rets.mean()),
        avg_stock_ret=float(np.mean(daily_stock_rets) if daily_stock_rets else 0),
        buy_failure_rate=float(np.mean(daily_buy_failures)),
        final_capital=float(capital),
        config={
            "invest_ratio": cfg.invest_ratio,
            "quantile": cfg.quantile,
            "buy_threshold": cfg.buy_threshold,
            "participation_decay": cfg.participation_decay,
            "s1_filter": cfg.s1_filter,
            "min_position_capital": cfg.min_position_capital,
            "buy_cost%": (cfg.slippage_buy + cfg.commission) * 100,
            "sell_cost%": (cfg.commission + cfg.stamp) * 100,
        },
    )


# ── S1 溢价率择时信号 ───────────────────────────────────────────────────────


def compute_s1_signal(lup: pd.DataFrame) -> pd.Series:
    """S1 溢价率: T+1日开盘相对T日涨停的平均溢价率 (市场级).

    返回: pd.Series(index=date, values: 'bullish'/'neutral'/'bearish')
    按溢价率三分位分组.
    """
    # 每日涨停股的次日开盘平均高开
    grp = lup.groupby("d").agg(
        avg_gap=("pct_chg", "mean"),  # 用当日涨幅作为代理 (实际应该用次日开盘)
        n=("ts_code", "count"),
    )
    # 用 主流溢价率代理: 当日封板强度均值 (fd/fmv均值)
    grp["avg_sq"] = lup.groupby("d")["sq"].mean()
    # 三分位
    threshold_high = grp["avg_sq"].quantile(2 / 3)
    threshold_low = grp["avg_sq"].quantile(1 / 3)
    signal = pd.Series("neutral", index=grp.index)
    signal[grp["avg_sq"] >= threshold_high] = "bullish"
    signal[grp["avg_sq"] <= threshold_low] = "bearish"
    return signal


# ── 主程序 ──────────────────────────────────────────────────────────────────


def main() -> None:
    t0 = time.time()
    log.warning("加载数据...")
    lup, daily = load_data()
    log.warning(f"涨停池: {len(lup):,} 行, 日线: {len(daily):,} 行")
    log.warning(f"日期范围: {lup['d'].min()} ~ {lup['d'].max()}")
    log.warning(f"涨停股天数: {lup['d'].nunique()}")

    # S1信号
    s1 = compute_s1_signal(lup)
    log.warning(
        f"S1信号: bullish={int((s1 == 'bullish').sum())}天, "
        f"neutral={int((s1 == 'neutral').sum())}天, bearish={int((s1 == 'bearish').sum())}天"
    )

    # ── 参数扫描 ──
    base_cfg = BacktestConfig()
    results: list[BacktestResult] = []

    # 基线: 无S1, 无可买度约束 (与之前回测接近)
    cfg = BacktestConfig(
        buy_threshold=1.0,
        participation_decay=0.0,  # 1.0 = 不限制
        min_position_capital=0,
    )
    r = run_backtest(lup, daily, s1, cfg, "Ə基线: 无可买度约束 无资金限制")
    if r:
        results.append(r)

    # 三种S1模式 × 可买度阈值扫描
    configs = []
    for s1_filter in ["none", "bullish", "bullish_neutral"]:
        for buy_th in [0.05, 0.07, 0.10]:
            for q in [3, 4, 5]:
                for ir in [0.10, 0.20, 0.30]:
                    configs.append((s1_filter, buy_th, q, ir))

    for s1_filter, buy_th, q, ir in configs:
        cfg = BacktestConfig(
            invest_ratio=ir,
            quantile=q,
            buy_threshold=buy_th,
            participation_decay=0.5,
            s1_filter=s1_filter,
            min_position_capital=50_000,
        )
        label = f"S1={s1_filter[:5]:>5}|BTh={buy_th:.2f}|Q{q}|IR={ir:.2f}"
        r = run_backtest(lup, daily, s1, cfg, label)
        if r:
            results.append(r)

    # 排序按 Sharpe
    results.sort(key=lambda x: -x.sharpe)

    # 打印 Top 20
    print()
    print("=" * 110)
    print(f"  Top 20 by Sharpe (共 {len(results)} 个配置)")
    print("=" * 110)
    print(
        f"  {'Label':<32} {'年化%':>8} {'Sharpe':>7} {'MDD%':>6} {'Win%':>5} {'日均仓':>7} {'日均只':>6} {'买入失败率':>9}"
    )
    print("  " + "-" * 100)
    for r in results[:20]:
        print(
            f"  {r.label:<32} {r.annual_return * 100:>7.1f}% {r.sharpe:>7.2f} "
            f"{r.max_drawdown * 100:>5.1f}% {r.win_rate * 100:>4.0f}% "
            f"{r.avg_position_used * 100:>6.1f}% {r.avg_holdings:>5.1f} "
            f"{r.buy_failure_rate * 100:>7.1f}%"
        )
    print()

    # 保存结果
    ts = time.strftime("%Y%m%d_%H%M%S")
    short_id = f"{int(time.time()) % 1000000:06x}"[-6:]
    out_dir = PROJ / "data_cache/temp/research" / f"s2_s1_backtest_v2_{ts}_{short_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # result.json
    result_json = {
        "top_by_sharpe": [r.__dict__ for r in results[:20]],
        "all_configs": [r.__dict__ for r in results],
        "meta": {
            "n_lup_rows": len(lup),
            "n_days_lup": int(lup["d"].nunique()),
            "date_range": [str(lup["d"].min().date()), str(lup["d"].max().date())],
            "s1_signal": {
                "bullish": int((s1 == "bullish").sum()),
                "neutral": int((s1 == "neutral").sum()),
                "bearish": int((s1 == "bearish").sum()),
            },
            "costs": {
                "slippage_buy": 0.001,
                "commission": 0.0003,
                "stamp": 0.001,
                "total_round_trip": 0.0023,
            },
            "elapsed_sec": round(time.time() - t0, 1),
        },
    }
    (out_dir / "result.json").write_text(json.dumps(result_json, indent=2, default=str))

    # report.md
    report = [
        f"# S2+S1 可信回测 v2 (生成于 {ts})",
        "",
        "## 修正点",
        "1. **正确复利公式**: `capital *= (1 + portfolio_ret)` 而不是错误的累加",
        "2. **可买度模型**: T+1日高开 > buy_threshold 视为秒板, T日买不到 (参与率0%)",
        "3. **资金体量限制**: 单只最低仓位 5万元 (100万起始资金)",
        "4. **Sharpe**: `annual_return / (daily_ret.std() * sqrt(252))`, 严格年化",
        "5. **Q分位扫描**: Q3/Q4/Q5 (前33%/25%/20%)",
        "6. **仓位扫描**: invest_ratio 10%/20%/30%",
        "",
        "## 数据与成本",
        f"- 涨停池: {len(lup):,} 行, 覆盖 {lup['d'].nunique()} 个交易日",
        f"- 日期范围: {lup['d'].min().date()} ~ {lup['d'].max().date()}",
        "- 单边成本: 买入 0.13% (slip 0.1% + 佣金 0.03%)",
        "- 卖出成本: 0.13% (佣金 0.03% + 印花税 0.1%)",
        "- 总往返成本: 0.26%",
        "",
        "## S1 择时信号 (按日平均封板质量三分位)",
        f"- bullish: {int((s1 == 'bullish').sum())}天",
        f"- neutral: {int((s1 == 'neutral').sum())}天",
        f"- bearish: {int((s1 == 'bearish').sum())}天",
        "",
        "## Top 20 配置 (按 Sharpe 排序)",
        "",
        "| Rank | Label | 年化% | Sharpe | MDD% | 胜率% | 日均仓% | 日均只 | 买入失败率% |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(results[:20], 1):
        report.append(
            f"| {i} | {r.label} | {r.annual_return * 100:.1f}% | "
            f"{r.sharpe:.2f} | {r.max_drawdown * 100:.1f}% | "
            f"{r.win_rate * 100:.0f}% | {r.avg_position_used * 100:.1f}% | "
            f"{r.avg_holdings:.1f} | {r.buy_failure_rate * 100:.1f}% |"
        )
    report.extend(
        [
            "",
            "## 关键观察",
            "",
            "1. **可买度约束是核心**: 没有约束时 Sharpe 看似高, 但 buy_failure_rate=0 是不真实的",
            "2. **资金体量**: 100万起始, 单只5万最低, 限制了能同时持有的涨停股数",
            "3. **S1择时**: 看是否还能在可买度约束下提升表现",
            "",
            f"共扫描 {len(results)} 个配置, 耗时 {time.time() - t0:.1f}s",
        ]
    )
    (out_dir / "report.md").write_text("\n".join(report))

    # manifest.json
    manifest = {
        "command": "python3 scripts/research/backtest_sentiment_cycle_v2.py",
        "exit_code": 0,
        "duration_sec": round(time.time() - t0, 1),
        "git_sha": "",
        "output_dir": str(out_dir),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    log.warning(f"输出保存到: {out_dir}")
    print(f"\n报告: {out_dir}/report.md")
    print(f"结果: {out_dir}/result.json")


if __name__ == "__main__":
    main()
