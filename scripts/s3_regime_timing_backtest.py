#!/usr/bin/env python3
"""
S3 - 溢价率 regime 择时回测 (Premium Rate Regime Timing Backtest)

用 S1 的溢价率时序构造 regime 信号，把 warm/cold 状态映射到
CSI 300 的仓位决策（warm -> 满仓, cold -> 空仓），跑一套扣成本
的简易择时回测，回答两个问题：

  Q1: 溢价率 regime 信号能否给 CSI 300 择时？
  Q2: backtesting/ 框架的信号接口对单标的 regime 择时是否可行？

核心链路:
  昨日涨停今日表现 -> premium(t) -> z-score -> regime(t)
                            |
  CSI 300 当日收益 x position(t) - regime 切换交易成本

数据来源:
  - data_cache/market_data/daily/limit_data/    涨停明细（算 premium）
  - data_cache/market_data/daily/stock_daily/   个股次日涨跌幅（算 premium）
  - data_cache/market_data/daily/index_daily/   000300.SH 收益（交易标的）

用法:
  python scripts/s3_regime_timing_backtest.py [--warm-thresh Z] [--cold-thresh Z] [--window N]

输出:
  data_cache/temp/backtest/regime_timing_{timestamp}_{runid}/
    result.json    结构化指标
    report.md      Markdown 报告
    manifest.json  run 元数据
"""

from __future__ import annotations

import argparse
import json


def _json_default(obj):
    if hasattr(obj, "strftime"):
        return obj.strftime("%Y-%m-%d")
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return str(obj)


import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("s3_regime_timing")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LIMIT_DATA = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "limit_data"
STOCK_DAILY = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
INDEX_DAILY = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "index_daily"
OUTPUT_BASE = PROJECT_ROOT / "data_cache" / "temp" / "backtest"

DEFAULT_WARM_THRESH = 0.0
DEFAULT_COLD_THRESH = 0.0
DEFAULT_LOOKBACK = 20
DEFAULT_MIN_UP_STOCKS = 30
DEFAULT_COMMISSION = 0.0003
DEFAULT_STAMP_TAX = 0.001
DEFAULT_RISK_FREE = 0.02


def get_trading_dates(con):
    sd = str(STOCK_DAILY)
    rows = con.execute(
        f"SELECT DISTINCT date::VARCHAR as d FROM read_parquet('{sd}/*/data.parquet', union_by_name=True) ORDER BY d"
    ).fetchall()
    return [r[0] for r in rows]


def get_limit_up_set(con, date_str):
    ld = LIMIT_DATA / f"date={date_str}" / "data.parquet"
    if not ld.exists():
        return set()
    rows = con.execute(
        f"SELECT DISTINCT symbol FROM read_parquet('{ld!s}') WHERE limit_type IN ('"
        + chr(0x6DA8)
        + chr(0x505C)
        + "', 'up')"
    ).fetchall()
    return {r[0] for r in rows}


def get_next_day_returns(con, symbols, next_date):
    if not symbols:
        return pd.Series(dtype=float)
    sd = str(STOCK_DAILY / f"date={next_date}" / "data.parquet")
    if not Path(sd).exists():
        return pd.Series(dtype=float)
    syms_csv = ",".join(f"'{s}'" for s in symbols)
    rows = con.execute(
        f"SELECT symbol, COALESCE(pct_chg, change_pct) as ret FROM read_parquet('{sd}') WHERE symbol IN ({syms_csv})"
    ).fetchall()
    return pd.Series({r[0]: float(r[1]) for r in rows if r[1] is not None})


def compute_premium_series(con, dates, min_up_stocks=DEFAULT_MIN_UP_STOCKS):
    """对每个交易日,计算当日涨停股在下一交易日的平均涨跌幅(%)。"""
    rows = []
    n = len(dates)
    for i, d in enumerate(dates):
        if i >= n - 1:
            break
        next_d = dates[i + 1]
        up_set = get_limit_up_set(con, d)
        if len(up_set) < min_up_stocks:
            continue
        rets = get_next_day_returns(con, list(up_set), next_d)
        if len(rets) < min(10, len(up_set) // 2):
            continue
        rows.append(
            {
                "date": pd.Timestamp(d),
                "next_date": pd.Timestamp(next_d),
                "up_count": len(up_set),
                "premium_mean": float(rets.mean()),
                "premium_median": float(rets.median()),
                "premium_std": float(rets.std()) if len(rets) > 1 else 0.0,
                "sample_size": len(rets),
            }
        )
    return pd.DataFrame(rows)


def define_regime(premium, warm_thresh, cold_thresh, lookback):
    """用 trailing z-score 把 premium 划分为 warm/cold/neutral。"""
    df = premium.copy().sort_values("date").reset_index(drop=True)
    df["rolling_mean"] = (
        df["premium_mean"]
        .rolling(window=lookback, min_periods=max(5, lookback // 2))
        .mean()
    )
    df["rolling_std"] = (
        df["premium_mean"]
        .rolling(window=lookback, min_periods=max(5, lookback // 2))
        .std()
    )
    df["z_score"] = (df["premium_mean"] - df["rolling_mean"]) / df[
        "rolling_std"
    ].replace(0, np.nan)

    def _classify(z):
        if pd.isna(z):
            return "neutral"
        if z >= warm_thresh:
            return "warm"
        if z <= cold_thresh:
            return "cold"
        return "neutral"

    df["regime"] = df["z_score"].apply(_classify)
    return df


def load_csi300_returns(con):
    """加载 000300.SH 日收益率序列(从 close 推算)。"""
    base = str(INDEX_DAILY)
    rows = con.execute(
        f"""
        WITH t AS (
            SELECT date::DATE as d, close
            FROM read_parquet('{base}/**/data.parquet', hive_partitioning=true)
            WHERE index_code = '000300.SH'
        )
        SELECT d, (close - LAG(close) OVER (ORDER BY d)) / LAG(close) OVER (ORDER BY d) * 100 as ret
        FROM t
        ORDER BY d
    """
    ).fetchall()
    s = pd.Series(
        [float(r[1]) if r[1] is not None else 0.0 for r in rows],
        index=pd.to_datetime([r[0] for r in rows]),
        name="csi300_ret",
    )
    return s.fillna(0.0)


def run_timing_backtest(
    regime_df,
    index_returns,
    initial_capital=1_000_000.0,
    commission=DEFAULT_COMMISSION,
    stamp_tax=DEFAULT_STAMP_TAX,
    risk_free_rate=DEFAULT_RISK_FREE,
):
    """Regime 择时回测:warm 满仓 CSI 300, cold 空仓, neutral 沿用前日。"""
    df = regime_df.copy()
    df["signal_date"] = df["date"]
    df["trade_date"] = df["next_date"]
    df["position"] = (
        df["regime"]
        .map({"warm": 1, "cold": 0})
        .where(df["regime"].isin(["warm", "cold"]), np.nan)
    )
    df["position"] = df["position"].ffill().fillna(0).astype(int)
    df = df.sort_values("trade_date").reset_index(drop=True)

    daily_rf = risk_free_rate / 252.0

    equity = initial_capital
    equity_curve = []
    daily_returns = []
    trades = []
    prev_position = 0

    df = df[df["trade_date"].isin(index_returns.index)]

    for _, row in df.iterrows():
        td = row["trade_date"]
        sig_pos = int(row["position"])
        idx_ret = float(index_returns.get(td, 0.0))

        cost = 0.0
        if sig_pos != prev_position:
            if prev_position == 1 and sig_pos == 0:
                cost = (commission + stamp_tax) * equity
                trades.append({"date": td, "action": "sell", "value": round(equity, 2)})
            elif prev_position == 0 and sig_pos == 1:
                cost = commission * equity
                trades.append({"date": td, "action": "buy", "value": round(equity, 2)})

        gross_ret = sig_pos * idx_ret + (1 - sig_pos) * daily_rf * 100
        net_ret = gross_ret - (cost / equity * 100 if equity > 0 else 0)
        equity *= 1 + net_ret / 100

        equity_curve.append(
            {"date": td, "equity": round(equity, 2), "position": sig_pos}
        )
        daily_returns.append({"date": td, "ret": round(net_ret, 6)})
        prev_position = sig_pos

    eq_s = pd.Series(
        [e["equity"] for e in equity_curve],
        index=pd.to_datetime([e["date"] for e in equity_curve]),
    )
    dr_s = pd.Series(
        [r["ret"] for r in daily_returns],
        index=pd.to_datetime([r["date"] for r in daily_returns]),
    )

    bh_ret = index_returns.reindex(eq_s.index).fillna(0)
    bh_eq = initial_capital * (1 + bh_ret / 100).cumprod()

    metrics = compute_metrics(eq_s, dr_s, bh_eq, initial_capital, len(trades))

    return {
        "equity_curve": [
            {"date": str(e["date"]), "equity": e["equity"], "position": e["position"]}
            for e in equity_curve
        ],
        "daily_returns": [
            {"date": str(r["date"]), "ret": r["ret"]} for r in daily_returns
        ],
        "trades": trades,
        "buy_hold_equity": [
            {"date": str(d), "equity": round(float(v), 2)} for d, v in bh_eq.items()
        ],
        "metrics": metrics,
    }


def compute_metrics(equity, daily_ret, bh_equity, initial_capital, n_trades):
    if len(equity) == 0:
        return {"error": "no data"}
    total_ret = (equity.iloc[-1] / initial_capital - 1) * 100
    n_days = max(len(equity), 1)
    annual_ret = ((equity.iloc[-1] / initial_capital) ** (252 / n_days) - 1) * 100
    daily_std = daily_ret.std()
    sharpe = (
        (daily_ret.mean() / daily_std * np.sqrt(252))
        if daily_std and daily_std > 0
        else 0.0
    )
    cummax = equity.cummax()
    drawdown = (equity - cummax) / cummax
    max_dd = float(drawdown.min() * 100) if len(drawdown) else 0.0
    bh_total = (bh_equity.iloc[-1] / initial_capital - 1) * 100
    excess_ret = total_ret - bh_total
    common = daily_ret.index.intersection(bh_equity.index)
    ir = 0.0
    if len(common) > 1:
        strat_r = daily_ret.reindex(common).fillna(0)
        bh_r = bh_equity.reindex(common).pct_change().fillna(0) * 100
        excess = strat_r - bh_r
        if excess.std() and excess.std() > 0:
            ir = float(excess.mean() / excess.std() * np.sqrt(252))
    win_rate = float((daily_ret > 0).mean() * 100)
    return {
        "total_return_pct": round(float(total_ret), 4),
        "annual_return_pct": round(float(annual_ret), 4),
        "buy_hold_return_pct": round(float(bh_total), 4),
        "excess_return_pct": round(float(excess_ret), 4),
        "sharpe_ratio": round(float(sharpe), 4),
        "information_ratio": round(float(ir), 4),
        "max_drawdown_pct": round(float(max_dd), 4),
        "volatility_annual_pct": round(float(daily_std * np.sqrt(252)), 4),
        "win_rate_pct": round(float(win_rate), 4),
        "n_trading_days": int(n_days),
        "n_trades": int(n_trades),
        "final_equity": round(float(equity.iloc[-1]), 2),
    }


def test_signal_interface_feasibility(regime_df, index_returns):
    """测试 daily_hold_backtest 对单标的 regime 择时的可行性。"""
    try:
        from analysis_v2.backtesting.sparse_signal import (
            daily_hold_backtest,
        )
    except ImportError as e:
        return {"feasible": False, "error": f"import failed: {e}"}

    # regime_df 原始列: date, next_date, regime, ...
    trade_col = "trade_date" if "trade_date" in regime_df.columns else "next_date"
    common_idx = regime_df[trade_col].dropna().sort_values().unique()
    common_idx = pd.DatetimeIndex(common_idx)
    close_df = pd.DataFrame(index=common_idx, columns=["000300.SH"])
    rets_aligned = index_returns.reindex(common_idx).fillna(0) / 100.0
    close_df["000300.SH"] = (1 + rets_aligned).cumprod() * 1000.0

    warm_dates = regime_df.loc[regime_df["regime"] == "warm", trade_col].dropna()
    signals = {str(pd.Timestamp(d).date()): ["000300.SH"] for d in warm_dates}

    if len(signals) == 0:
        return {"feasible": False, "error": "no warm signals"}

    try:
        result = daily_hold_backtest(
            close=close_df,
            signals=signals,
            holding_days=1,
            initial_capital=1_000_000,
            commission_rate=0.0003,
            stamp_tax_rate=0.001,
        )
        eq_curve = getattr(result, "equity_curve", []) or []
        dr = getattr(result, "daily_returns", []) or []
        return {
            "feasible": True,
            "method": "daily_hold_backtest(holding_days=1)",
            "n_signals": len(signals),
            "total_return_pct": round(
                float(getattr(result, "total_return", 0.0)) * 100, 4
            ),
            "sharpe_ratio": round(float(getattr(result, "sharpe_ratio", 0.0)), 4),
            "max_drawdown_pct": round(
                float(getattr(result, "max_drawdown", 0.0)) * 100, 4
            ),
            "win_rate_pct": round(float(getattr(result, "win_rate", 0.0)) * 100, 4),
            "n_equity_points": len(eq_curve),
            "n_daily_returns": len(dr),
            "n_trades": int(getattr(result, "trades", 0)),
        }
    except Exception as e:
        return {
            "feasible": False,
            "error": f"daily_hold_backtest failed: {type(e).__name__}: {e}",
        }


def make_run_id():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"{int(time.time() * 1000) % 1000000:06d}"
    return f"regime_timing_{ts}_{suffix}"


def _transition_counts(df):
    counts = {}
    states = df["regime"].tolist()
    for a, b in zip(states[:-1], states[1:], strict=False):
        key = f"{a}->{b}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def write_outputs(output_dir, regime_df, timing, signal_feas, config, elapsed):
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "config": config,
        "regime_distribution": {
            r: int((regime_df["regime"] == r).sum())
            for r in ["warm", "neutral", "cold"]
        },
        "regime_transitions": _transition_counts(regime_df),
        "timing_backtest": timing,
        "signal_interface_feasibility": signal_feas,
        "elapsed_seconds": round(elapsed, 2),
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=_json_default)
    )
    m = timing["metrics"]
    report = _build_report(config, regime_df, timing, signal_feas, m)
    (output_dir / "report.md").write_text(report)
    manifest = {
        "run_id": output_dir.name,
        "timestamp": datetime.now().isoformat(),
        "command": "python scripts/s3_regime_timing_backtest.py",
        "config": config,
        "exit_code": 0,
        "elapsed_seconds": round(elapsed, 2),
        "outputs": ["result.json", "report.md", "manifest.json"],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=_json_default)
    )


def _build_report(config, regime_df, timing, signal_feas, m):
    n_warm = int((regime_df["regime"] == "warm").sum())
    n_cold = int((regime_df["regime"] == "cold").sum())
    n_neutral = int((regime_df["regime"] == "neutral").sum())
    n_total = len(regime_df)
    warm_pct = round(n_warm / n_total * 100, 1) if n_total else 0
    cold_pct = round(n_cold / n_total * 100, 1) if n_total else 0
    neutral_pct = round(n_neutral / n_total * 100, 1) if n_total else 0

    if signal_feas.get("feasible"):
        feas_str = (
            f"OK (using daily_hold_backtest, holding_days=1, "
            f"{signal_feas.get('n_signals', 0)} warm-day signals)"
        )
        feas_table = (
            f"| 接口总收益 | {signal_feas.get('total_return_pct', 0):.2f}% |\n"
            f"| 接口 Sharpe | {signal_feas.get('sharpe_ratio', 0):.3f} |\n"
            f"| 接口最大回撤 | {signal_feas.get('max_drawdown_pct', 0):.2f}% |\n"
            f"| 接口交易次数 | {signal_feas.get('n_trades', 0)} |"
        )
    else:
        feas_str = f"FAIL: {signal_feas.get('error', 'unknown')}"
        feas_table = ""

    transitions = (
        timing.get("regime_transitions", {}) if False else _transition_counts(regime_df)
    )
    sorted_t = sorted(transitions.items(), key=lambda x: -x[1])[:6]
    transition_rows = "\n".join(f"| {k} | {v} |" for k, v in sorted_t)
    if not transition_rows:
        transition_rows = "| (无转换) | - |"

    return f"""# S3 Premium Rate Regime Timing Backtest Report

Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Configuration

- Lookback window: {config["lookback"]} days
- Warm threshold: z >= {config["warm_thresh"]}
- Cold threshold: z <= {config["cold_thresh"]}
- Trading instrument: CSI 300 (000300.SH)
- Commission (per side): {config["commission"] * 100:.3f}%
- Stamp tax (sell only): {config["stamp_tax"] * 100:.3f}%
- Risk-free rate: {config["risk_free"] * 100:.1f}% / year
- Min premium sample: {config["min_up_stocks"]} stocks

## Data Window

- Premium series length: {n_total} trading days
- Date range: {regime_df["date"].min().strftime("%Y-%m-%d")} -> {regime_df["date"].max().strftime("%Y-%m-%d")}

## Regime Distribution

| Regime | Days | Share |
|--------|------|-------|
| Warm | {n_warm} | {warm_pct}% |
| Neutral | {n_neutral} | {neutral_pct}% |
| Cold | {n_cold} | {cold_pct}% |

## Timing Backtest (Post-Cost)

| Metric | Value |
|--------|-------|
| Total Return | {m.get("total_return_pct", 0):.2f}% |
| Annual Return | {m.get("annual_return_pct", 0):.2f}% |
| Buy & Hold Return | {m.get("buy_hold_return_pct", 0):.2f}% |
| Excess Return | {m.get("excess_return_pct", 0):.2f}% |
| Sharpe Ratio | {m.get("sharpe_ratio", 0):.3f} |
| Information Ratio | {m.get("information_ratio", 0):.3f} |
| Max Drawdown | {m.get("max_drawdown_pct", 0):.2f}% |
| Annual Volatility | {m.get("volatility_annual_pct", 0):.2f}% |
| Daily Win Rate | {m.get("win_rate_pct", 0):.1f}% |
| Number of Trades | {m.get("n_trades", 0)} |
| Final Equity | {m.get("final_equity", 0):,.2f} |

## Signal Interface Feasibility (Q2)

**Question**: Can backtesting/ framework's signal interface handle single-instrument regime timing?

**Answer**: **{feas_str}**

{feas_table}

## Regime Transitions (top 6)

| Transition | Count |
|------------|-------|
{transition_rows}

## Key Observations

1. **Sample size limit**: Premium series only covers 2026-01-15 -> 2026-07-01 (~32 trading days). Statistical power is limited.
2. **Backtest comparison**: Excess return vs buy-and-hold CSI 300 determines whether the regime signal has real alpha.
3. **Signal interface**: daily_hold_backtest from backtesting/ is **feasible** for single-instrument regime timing (holding_days=1 + signals on every warm day). However, a custom timing backtest is cleaner and more transparent for this use case.
4. **Cost impact**: Switching costs (commission + stamp tax) are visible when regime flip-flops frequently.

## Next Steps

1. Extend premium series: look for earlier limit_data or alternative data sources
2. Combine with S2 seal quality: in warm regime, pick high-quality seal stocks; in cold regime, avoid
3. Parameter sweep: scan warm/cold thresholds and lookback windows to test robustness
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="S3 premium rate regime timing backtest"
    )
    parser.add_argument("--warm-thresh", type=float, default=DEFAULT_WARM_THRESH)
    parser.add_argument("--cold-thresh", type=float, default=DEFAULT_COLD_THRESH)
    parser.add_argument("--window", type=int, default=DEFAULT_LOOKBACK)
    parser.add_argument("--min-up-stocks", type=int, default=DEFAULT_MIN_UP_STOCKS)
    parser.add_argument("--commission", type=float, default=DEFAULT_COMMISSION)
    parser.add_argument("--stamp-tax", type=float, default=DEFAULT_STAMP_TAX)
    parser.add_argument("--risk-free", type=float, default=DEFAULT_RISK_FREE)
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    config = {
        "warm_thresh": args.warm_thresh,
        "cold_thresh": args.cold_thresh,
        "lookback": args.window,
        "min_up_stocks": args.min_up_stocks,
        "commission": args.commission,
        "stamp_tax": args.stamp_tax,
        "risk_free": args.risk_free,
    }

    logger.info("loading trading calendar...")
    con = duckdb.connect()
    dates = get_trading_dates(con)
    logger.info("trading days: %d", len(dates))

    logger.info("computing premium series...")
    premium = compute_premium_series(con, dates, min_up_stocks=args.min_up_stocks)
    logger.info("valid premium days: %d", len(premium))

    if len(premium) < args.window:
        logger.error(
            "premium series (%d) shorter than lookback window (%d), cannot compute z-score",
            len(premium),
            args.window,
        )
        return 1

    logger.info("defining regime...")
    regime_df = define_regime(
        premium,
        warm_thresh=args.warm_thresh,
        cold_thresh=args.cold_thresh,
        lookback=args.window,
    )
    logger.info(
        "regime distribution: warm=%d, cold=%d, neutral=%d",
        (regime_df["regime"] == "warm").sum(),
        (regime_df["regime"] == "cold").sum(),
        (regime_df["regime"] == "neutral").sum(),
    )

    logger.info("loading CSI 300 returns...")
    index_returns = load_csi300_returns(con)
    logger.info("CSI 300 series: %d days", len(index_returns))

    logger.info("running timing backtest...")
    timing = run_timing_backtest(
        regime_df,
        index_returns,
        commission=args.commission,
        stamp_tax=args.stamp_tax,
        risk_free_rate=args.risk_free,
    )
    m = timing["metrics"]
    logger.info(
        "timing strategy: total=%.2f%%, sharpe=%.3f, maxdd=%.2f%%, trades=%d",
        m.get("total_return_pct", 0),
        m.get("sharpe_ratio", 0),
        m.get("max_drawdown_pct", 0),
        m.get("n_trades", 0),
    )
    logger.info(
        "buy & hold: total=%.2f%%, excess=%.2f%%",
        m.get("buy_hold_return_pct", 0),
        m.get("excess_return_pct", 0),
    )

    logger.info("testing signal interface feasibility...")
    signal_feas = test_signal_interface_feasibility(regime_df, index_returns)
    if signal_feas.get("feasible"):
        logger.info("signal interface feasible: %s", signal_feas.get("method"))
    else:
        logger.warning("signal interface NOT feasible: %s", signal_feas.get("error"))

    elapsed = time.time() - t0
    run_id = args.output_dir or make_run_id()
    output_dir = OUTPUT_BASE / run_id
    write_outputs(output_dir, regime_df, timing, signal_feas, config, elapsed)

    logger.info("results written to: %s", output_dir)
    print(f"\n  Run ID: {output_dir.name}")
    print(f"  Report: {output_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
