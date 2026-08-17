#!/usr/bin/env python3
"""ETF 动量轮动回测 — 斜率动量 + 市场宽度/RSRS 择时过滤。

基于 testlixingren/etf_rotation_framework/ 的完整策略框架，适配
analysis_v2 数据基础设施。

策略流程:
  1. 加载所有 ETF 的日行情 (close, high, low)
  2. 计算斜率动量因子 (scipy.stats.linregress, N 日窗口)
  3. 可选择时过滤:
     - breadth:  市场宽度 (CSI500 成分股收盘价 > MA20 比例)
     - rsrs:     RSRS 择时 (ETF 高-低回归斜率 × R²)
     - combined: 宽度 + RSRS 联合过滤
  4. 每月选 top-N 只动量最强的 ETF 持仓
  5. 计算绩效指标并输出标准报告

数据: data_cache/market_data/daily/{etf_hist,stock_daily,index_weight}
输出: data_cache/temp/backtest/<run_id>/{result.json,report.md,manifest.json}

用法:
  uv run python3 scripts/etf_momentum_rotation_backtest.py
  uv run python3 scripts/etf_momentum_rotation_backtest.py \\
      --start 2023-01-01 --end 2026-07-01 --top-n 5 --timing breadth
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis_v2.core.config import PROJECT_ROOT, TEMP_BACKTEST_DIR

# ── 默认策略参数 ────────────────────────────────────────────────────
DEFAULT_TOP_N = 5  # 持仓 ETF 数量
DEFAULT_HOLD_PERIOD = 21  # 调仓周期（交易日 ≈ 月频）
DEFAULT_MOMENTUM_WINDOW = 20  # 动量计算窗口（日）
DEFAULT_TIMING_MODE = "combined"  # 择时模式
DEFAULT_ETF_MIN_VOLUME = 1e7  # 最低日均成交额

ETF_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "etf_hist"
STOCK_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
INDEX_WEIGHT_DIR = (
    PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "index_weight"
)


# ── 数据加载 ────────────────────────────────────────────────────────


def _scan_partitions(
    data_dir: Path,
    columns: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """扫描 date=YYYY-MM-DD 分区，合并为一个 DataFrame。"""
    records: list[pd.DataFrame] = []
    start_dt = pd.Timestamp(start) if start else pd.Timestamp.min
    end_dt = pd.Timestamp(end) if end else pd.Timestamp.max

    date_dirs = sorted(data_dir.glob("date=*/data.parquet"))
    for parquet_path in date_dirs:
        date_str = parquet_path.parent.name.removeprefix("date=")
        date = pd.Timestamp(date_str)
        if date < start_dt or date > end_dt:
            continue
        try:
            df = pd.read_parquet(parquet_path, columns=columns)
            if not df.empty:
                df["date"] = date
                records.append(df)
        except Exception:
            continue
    if not records:
        return pd.DataFrame()
    return pd.concat(records, ignore_index=True)


def _pivot_panel(
    df: pd.DataFrame,
    index_col: str = "date",
    cols_col: str = "etf_code",
    value_col: str = "close",
) -> pd.DataFrame:
    """长表 → (date × etf_code) 面板。"""
    if df.empty:
        return pd.DataFrame()
    wide = df.pivot_table(
        index=index_col, columns=cols_col, values=value_col, aggfunc="first"
    )
    wide.index = pd.DatetimeIndex(wide.index)
    return wide.sort_index()


def load_etf_prices(start: str, end: str) -> dict[str, pd.DataFrame]:
    """加载 ETF 价格面板 → {close, high, low}。"""
    raw = _scan_partitions(
        ETF_DIR,
        columns=["etf_code", "close", "high", "low", "amount"],
        start=start,
        end=end,
    )
    if raw.empty:
        return {}
    return {
        "close": _pivot_panel(raw, value_col="close"),
        "high": _pivot_panel(raw, value_col="high"),
        "low": _pivot_panel(raw, value_col="low"),
        "amount": _pivot_panel(raw, value_col="amount"),
    }


def load_stock_close(start: str, end: str) -> pd.DataFrame:
    """加载全市场股票收盘价（市场宽度用）。"""
    raw = _scan_partitions(STOCK_DIR, columns=["symbol", "close"], start=start, end=end)
    if raw.empty:
        return pd.DataFrame()
    return _pivot_panel(raw, cols_col="symbol", value_col="close")


def load_index_constituents(index_code: str, at_date: str) -> list[str]:
    """获取某指数在指定日期之前的最近快照成分股列表。"""
    start_dt = pd.Timestamp(at_date)
    best: tuple[int, str] | None = None
    for parquet_path in sorted(INDEX_WEIGHT_DIR.glob("date=*/data.parquet")):
        date_str = parquet_path.parent.name.removeprefix("date=")
        snap_date = pd.Timestamp(date_str)
        if snap_date > start_dt:
            continue
        days_diff = (start_dt - snap_date).days
        if best is None or days_diff < best[0]:
            best = (days_diff, str(parquet_path))
    if best is None:
        return []
    try:
        df = pd.read_parquet(best[1], columns=["index_code", "symbol"])
        return df[df["index_code"] == index_code]["symbol"].tolist()
    except Exception:
        return []


# ── 因子计算 ────────────────────────────────────────────────────────


def calc_slope_momentum(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """斜率动量：对过去 N 天做线性回归，返回斜率 × 100。

    数据先归一化到起始价格，消除量纲差异。
    """

    def _slope(series: pd.Series) -> float:
        vals = series.values.astype(np.float64)
        if len(vals) < window or np.isnan(vals).any():
            return np.nan
        normed = vals / vals[0]
        x = np.arange(len(normed))
        slope_val, *_ = stats.linregress(x, normed)
        return float(slope_val * 100)

    return prices.rolling(window).apply(_slope, raw=False)


def calc_return_momentum(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """收益率动量：N 日累计收益率。"""
    return prices.pct_change(window)


def calc_market_breadth(stock_close: pd.DataFrame, window: int = 20) -> pd.Series:
    """市场宽度：收盘价 > MA20 的股票占比。"""
    ma = stock_close.rolling(window).mean()
    return (stock_close > ma).mean(axis=1)


def calc_rsrs(
    high: pd.DataFrame,
    low: pd.DataFrame,
    window: int = 60,
    damped: bool = True,
) -> pd.DataFrame:
    """RSRS 择时指标（ETF 级别）。

    原始 RSRS = beta × R²
    钝化 RSRS = beta × R^(4 × vol_quantile)
    """
    etf_codes = high.columns.intersection(low.columns)

    def _rsrs(h: pd.Series, lvals: pd.Series) -> float:
        hvals = h.values.astype(np.float64)
        lv = lvals.values.astype(np.float64)
        if len(hvals) < window or np.isnan(hvals).any() or np.isnan(lv).any():
            return np.nan
        slope, _intercept, r_value, _p_value, _std_err = stats.linregress(lv, hvals)
        r_squared = r_value**2
        if not damped:
            return float(slope * r_squared)
        returns = np.diff(hvals) / hvals[:-1]
        vol_quantile = np.nanpercentile(np.abs(returns), 50) / (
            np.nanmax(np.abs(returns)) or 1
        )
        return float(slope * (r_value ** (4 * max(vol_quantile, 0.01))))

    result = pd.DataFrame(index=high.index, columns=etf_codes, dtype=float)
    for code in etf_codes:
        result[code] = (
            high[code]
            .rolling(window)
            .apply(lambda x, code=code: _rsrs(x, low[code].loc[x.index]), raw=False)
        )
    return result


def generate_timing_signal(
    breadth: pd.Series | None = None,
    rsrs: pd.DataFrame | None = None,
    mode: str = "combined",
    breadth_threshold: float = 0.5,
) -> pd.Series:
    """综合择时信号。"""
    idx: pd.Index | None = None
    signals: list[pd.Series] = []

    if mode == "none":
        return pd.Series(True)

    if mode in ("breadth", "combined") and breadth is not None:
        s = (breadth > breadth_threshold).astype(bool)
        signals.append(s)
        idx = breadth.index

    if mode in ("rsrs", "combined") and rsrs is not None:
        s = (rsrs.mean(axis=1) > 0).astype(bool)
        signals.append(s)
        idx = rsrs.index if idx is None else idx.intersection(rsrs.index)

    if not signals:
        return pd.Series(True)
    result = signals[0]
    for s in signals[1:]:
        result = result & s.reindex(result.index, fill_value=True)
    return result


# ── 指标计算 ────────────────────────────────────────────────────────


def calc_metrics(equity: pd.Series) -> dict:
    """从净值曲线计算回测指标。"""
    if equity.empty or len(equity) < 2:
        return {
            "total_return": 0.0,
            "annual_return": 0.0,
            "annual_volatility": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "calmar_ratio": 0.0,
            "win_rate": 0.0,
            "avg_gain": 0.0,
            "avg_loss": 0.0,
            "profit_factor": 0.0,
            "monthly_return_mean": 0.0,
            "monthly_win_rate": 0.0,
        }

    capital_init = equity.iloc[0]
    capital_final = equity.iloc[-1]
    daily_returns = equity.pct_change().dropna()

    total_return = (capital_final / capital_init - 1) * 100
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    annual_return = (
        ((capital_final / capital_init) ** (1 / years) - 1) * 100 if years > 0 else 0.0
    )

    annual_vol = float(daily_returns.std() * np.sqrt(252) * 100)

    peak = equity.cummax()
    dd = (equity - peak) / peak
    max_dd = float(dd.min() * 100)

    rf_annual = 0.02
    rf_daily = rf_annual / 252
    excess = daily_returns - rf_daily
    sharpe = float(
        (excess.mean() / excess.std() * np.sqrt(252)) if excess.std() > 0 else 0.0
    )

    downside = daily_returns[daily_returns < 0]
    downside_std = downside.std() if len(downside) > 0 else 1e-10
    sortino = float((daily_returns.mean() - rf_daily) / downside_std * np.sqrt(252))

    calmar = float(annual_return / abs(max_dd)) if abs(max_dd) > 1e-10 else 0.0

    monthly_returns = equity.resample("ME").last().pct_change().dropna() * 100
    winning_months = monthly_returns[monthly_returns > 0]
    losing_months = monthly_returns[monthly_returns < 0]
    monthly_win_rate = (
        len(winning_months) / len(monthly_returns) * 100
        if len(monthly_returns) > 0
        else 0.0
    )

    avg_gain = float(winning_months.mean()) if len(winning_months) > 0 else 0.0
    avg_loss = float(losing_months.mean()) if len(losing_months) > 0 else 0.0
    profit_factor = (
        abs(float(winning_months.sum() / losing_months.sum()))
        if losing_months.sum() != 0
        else -1.0
    )

    return {
        "total_return": round(total_return, 4),
        "annual_return": round(annual_return, 4),
        "annual_volatility": round(annual_vol, 4),
        "max_drawdown": round(max_dd, 4),
        "sharpe_ratio": round(sharpe, 4),
        "sortino_ratio": round(sortino, 4),
        "calmar_ratio": round(calmar, 4),
        "win_rate": round(monthly_win_rate, 2),
        "avg_gain": round(avg_gain, 4),
        "avg_loss": round(avg_loss, 4),
        "profit_factor": round(profit_factor, 4) if profit_factor != -1.0 else -1.0,
        "monthly_return_mean": round(float(monthly_returns.mean()), 4),
        "monthly_win_rate": round(monthly_win_rate, 2),
    }


# ── 回测主函数 ──────────────────────────────────────────────────────


def run_backtest(
    start: str = "2023-01-01",
    end: str = "2026-07-01",
    top_n: int = DEFAULT_TOP_N,
    hold_period: int = DEFAULT_HOLD_PERIOD,
    momentum_window: int = DEFAULT_MOMENTUM_WINDOW,
    timing_mode: str = DEFAULT_TIMING_MODE,
    min_volume: float = DEFAULT_ETF_MIN_VOLUME,
    initial_capital: float = 1_000_000,
    commission_rate: float = 0.0003,
) -> dict:
    """执行 ETF 动量轮动回测。"""
    t0 = time.time()

    print(f"[1/4] Loading data ({start} → {end})...")
    panels = load_etf_prices(start, end)
    if not panels:
        msg = "No ETF price data loaded — check data cache"
        raise ValueError(msg)

    close_panel = panels["close"].ffill()
    high_panel = panels["high"].ffill()
    low_panel = panels["low"].ffill()
    amount_panel = panels.get("amount")

    # 过滤低流动性 ETF
    if amount_panel is not None:
        avg_amount = amount_panel.mean()
        liquid = avg_amount[avg_amount > min_volume].index.tolist()
        close_panel = close_panel[liquid]
        high_panel = high_panel[liquid]
        low_panel = low_panel[liquid]

    total_etfs = len(close_panel.columns)
    trading_days = close_panel.index.sort_values()
    print(f"      ETFs loaded: {total_etfs}")
    print(f"      Trading days: {len(trading_days)}")

    # 调仓日历（每月第一个交易日）
    rebalance_dates: list[pd.Timestamp] = []
    last_month = -1
    for d in trading_days:
        if d.month != last_month:
            rebalance_dates.append(d)
            last_month = d.month
    print(f"      Rebalance dates: {len(rebalance_dates)} (monthly first day)")

    # 动量因子
    print("[2/4] Computing momentum factors...")
    momentum = calc_slope_momentum(close_panel, momentum_window)
    print(f"      Method: slope({momentum_window}d)")

    # 择时信号
    timing_signal: pd.Series | None = None
    if timing_mode != "none":
        print(f"[3/4] Computing timing signal (mode={timing_mode})...")

        breadth: pd.Series | None = None
        rsrs: pd.DataFrame | None = None

        if timing_mode in ("breadth", "combined"):
            print("      Loading stock prices for market breadth...")
            stock_close = load_stock_close(start, end)
            if not stock_close.empty:
                csi500_symbols = load_index_constituents("000905.SH", start)
                if csi500_symbols:
                    available = [s for s in csi500_symbols if s in stock_close.columns]
                    if available:
                        breadth = calc_market_breadth(stock_close[available])
                        print(
                            f"      Market breadth: {len(available)} stocks, "
                            f"mean={breadth.mean():.2%}"
                        )
                else:
                    breadth = calc_market_breadth(stock_close)
                    print(
                        f"      Market breadth (full market): mean={breadth.mean():.2%}"
                    )
            else:
                print("      ⚠ No stock daily data available — breadth disabled")

        if timing_mode in ("rsrs", "combined"):
            print("      Computing RSRS (ETF-level, damped)...")
            rsrs = calc_rsrs(high_panel, low_panel, damped=True)
            print(f"      RSRS: {len(rsrs.columns)} ETFs computed")

        timing_signal = generate_timing_signal(breadth, rsrs, timing_mode)
        if timing_signal is not None:
            print(f"      Timing signal: {timing_signal.mean():.2%} aggressive days")

    # 回测主循环
    print("[4/4] Running backtest simulation...")
    holdings: dict[str, float] = {}
    equity_series: list[tuple[pd.Timestamp, float]] = []
    n_trades = 0
    turnover_values: list[float] = []

    for _i, rb_date in enumerate(rebalance_dates):
        if rb_date not in trading_days:
            continue

        # 检查择时信号
        signal_ok = True
        if timing_signal is not None and rb_date in timing_signal.index:
            signal_ok = bool(timing_signal.loc[rb_date])

        if not signal_ok:
            cur_val = equity_series[-1][1] if equity_series else initial_capital
            holdings = {}
            equity_series.append((rb_date, cur_val))
            n_trades += 1
            continue

        current_prices = close_panel.loc[rb_date].dropna()
        available = [
            c
            for c in current_prices.index
            if pd.notna(current_prices[c]) and c in momentum.columns
        ]

        if len(available) < top_n:
            continue

        cur_momentum = momentum.loc[rb_date, available].dropna()
        if len(cur_momentum.dropna()) < top_n:
            continue
        selected = cur_momentum.nlargest(top_n).index.tolist()

        total_value = equity_series[-1][1] if equity_series else initial_capital
        price_dict = {
            c: float(current_prices[c]) for c in selected if c in current_prices.index
        }

        old_holdings = set(holdings.keys())
        new_holdings = set(selected)
        trade_count = len(old_holdings ^ new_holdings)
        turnover = trade_count / max(len(old_holdings) + len(new_holdings), 1)
        turnover_values.append(turnover)

        new_shares: dict[str, float] = {}
        for etf in selected:
            if etf in price_dict and price_dict[etf] > 0:
                target_value = total_value * (1.0 / len(selected))
                cost = target_value * commission_rate
                new_shares[etf] = (target_value - cost) / price_dict[etf]

        holdings = new_shares
        n_trades += trade_count
        equity_series.append((rb_date, total_value))

    # 插值每日净值
    filled_equity: list[tuple[pd.Timestamp, float]] = []
    last_known_value = initial_capital
    for d in trading_days:
        date_entries = [e for e in equity_series if e[0] == d]
        if date_entries:
            last_known_value = date_entries[0][1]
            filled_equity.append(date_entries[0])
        elif holdings and d in close_panel.index:
            value = sum(
                holdings.get(e, 0) * float(close_panel.loc[d, e])
                for e in holdings
                if e in close_panel.columns
            )
            if value > 0:
                last_known_value = value
                filled_equity.append((d, value))
        else:
            filled_equity.append((d, last_known_value))

    if not filled_equity:
        msg = "No equity data generated"
        raise ValueError(msg)

    equity = pd.Series(
        [v for _, v in filled_equity],
        index=pd.DatetimeIndex([d for d, _ in filled_equity]),
    ).sort_index()

    # 计算指标
    metrics = calc_metrics(equity)
    years = (
        (equity.index[-1] - equity.index[0]).days / 365.25 if len(equity) >= 2 else 0
    )
    avg_turnover = float(np.mean(turnover_values)) if turnover_values else 0.0

    results: dict = {
        "run_id": (
            f"etf_momentum_rotation_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        ),
        "status": "ok",
        "strategy": {
            "name": "ETF 动量轮动",
            "top_n": top_n,
            "hold_period_days": hold_period,
            "momentum_window": momentum_window,
            "momentum_method": "slope",
            "timing_mode": timing_mode,
            "commission_rate": commission_rate,
            "n_etfs_in_pool": total_etfs,
        },
        "period": {"start": start, "end": end, "years": round(years, 2)},
        "portfolio": {
            "initial_capital": initial_capital,
            "final_value": round(float(equity.iloc[-1]), 2),
            "n_trades": n_trades,
            "avg_turnover": round(avg_turnover, 4),
            "n_trading_days": len(trading_days),
        },
        "metrics": metrics,
        "equity_curve": {str(k.date()): round(float(v), 2) for k, v in equity.items()},
    }
    results["run_time_s"] = round(time.time() - t0, 2)

    # 打印摘要
    m = results["metrics"]
    p = results["portfolio"]
    yr = results["period"]["years"]
    print(f"\n{'=' * 55}")
    print("  ETF 动量轮动回测结果")
    print(f"{'=' * 55}")
    print(f"  期间:     {start} → {end} ({yr:.1f}年)")
    print(f"  仓位数:   {top_n}  择时: {timing_mode}")
    print(f"  初始:     ¥{initial_capital:,.0f}")
    print(f"  终值:     ¥{p['final_value']:,.0f}")
    print(f"  总收益:   {m['total_return']:.2f}%")
    print(f"  年化:     {m['annual_return']:.2f}%")
    print(f"  年化波动: {m['annual_volatility']:.2f}%")
    print(f"  最大回撤: {m['max_drawdown']:.2f}%")
    print(f"  夏普:     {m['sharpe_ratio']:.2f}")
    print(f"  Sortino:  {m['sortino_ratio']:.2f}")
    print(f"  Calmar:   {m['calmar_ratio']:.2f}")
    print(f"  月胜率:   {m['monthly_win_rate']:.1f}%")
    print(f"  交易次数: {p['n_trades']}  平均换手: {avg_turnover:.1%}")
    print(f"{'=' * 55}")
    print(f"  Run time: {results['run_time_s']}s")

    return results


# ── 输出 ────────────────────────────────────────────────────────────


def write_output(results: dict) -> Path:
    """写 result.json + report.md + manifest.json。"""
    run_id = results["run_id"]
    out_dir = TEMP_BACKTEST_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    m = results["metrics"]
    p = results["portfolio"]
    period = results["period"]
    strat = results["strategy"]

    (out_dir / "result.json").write_text(
        json.dumps(
            {k: v for k, v in results.items() if k != "equity_curve"},
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )

    timing_detail = ""
    if strat["timing_mode"] in ("breadth", "combined"):
        timing_detail += (
            f"- 市场宽度: CSI500 成分股收盘价 > MA({strat['momentum_window']}) 占比\n"
        )
    if strat["timing_mode"] in ("rsrs", "combined"):
        timing_detail += "- RSRS 择时: ETF 级别钝化 RSRS，窗口 60 日\n"

    report = f"""# ETF 动量轮动回测报告

## 策略配置
- 持仓数量: {strat["top_n"]}
- 动量窗口: {strat["momentum_window"]} 日
- 动量方法: {strat["momentum_method"]}
- 择时模式: {strat["timing_mode"]}
- ETF 池: {strat["n_etfs_in_pool"]} 只
{timing_detail}
## 期间
- {period["start"]} → {period["end"]} ({period["years"]:.1f}年)
- 交易日: {p["n_trading_days"]}

## 业绩指标
| 指标 | 值 |
|---|---|
| 初始资金 | ¥{p["initial_capital"]:,.0f} |
| 结束资金 | ¥{p["final_value"]:,.0f} |
| 总收益 | {m["total_return"]:.2f}% |
| **年化** | **{m["annual_return"]:.2f}%** |
| 年化波动 | {m["annual_volatility"]:.2f}% |
| **最大回撤** | **{m["max_drawdown"]:.2f}%** |
| **夏普** | **{m["sharpe_ratio"]:.2f}** |
| Sortino | {m["sortino_ratio"]:.2f} |
| Calmar | {m["calmar_ratio"]:.2f} |
| 月胜率 | {m["monthly_win_rate"]:.1f}% |
| 交易次数 | {p["n_trades"]} |
| 平均换手 | {p["avg_turnover"]:.1%} |

## 数据来源
- ETF 行情: `data_cache/market_data/daily/etf_hist/`
- 回测时间: {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}
"""
    (out_dir / "report.md").write_text(report)

    manifest = {
        "command": "scripts/etf_momentum_rotation_backtest.py",
        "args": (
            f"--start {period['start']} --end {period['end']} "
            f"--timing {strat['timing_mode']}"
        ),
        "exit_code": 0,
        "run_time_s": results["run_time_s"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\n✅ 输出目录: {out_dir}")
    return out_dir


def main():
    parser = argparse.ArgumentParser(
        description="ETF 动量轮动回测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-07-01")
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N, help="持仓数量")
    parser.add_argument(
        "--hold-period", type=int, default=DEFAULT_HOLD_PERIOD, help="调仓周期(日)"
    )
    parser.add_argument(
        "--momentum-window",
        type=int,
        default=DEFAULT_MOMENTUM_WINDOW,
        help="动量窗口(日)",
    )
    parser.add_argument(
        "--timing",
        default=DEFAULT_TIMING_MODE,
        choices=["none", "breadth", "rsrs", "combined"],
    )
    parser.add_argument("--capital", type=float, default=1_000_000, help="初始资金")
    args = parser.parse_args()

    results = run_backtest(
        start=args.start,
        end=args.end,
        top_n=args.top_n,
        hold_period=args.hold_period,
        momentum_window=args.momentum_window,
        timing_mode=args.timing,
        initial_capital=args.capital,
    )
    write_output(results)


if __name__ == "__main__":
    main()
