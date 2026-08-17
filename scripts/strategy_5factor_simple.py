#!/usr/bin/env python3
"""5-Factor Composite Strategy — 最小代码量拿最好效果

Signals (all z-score, daily cross-sectional):
  1. volume_1m (低量)     = -z(ln(vol_ma20/vol_ma120))  缩量
  2. cap_signal (低成交额) = -z(log(market_cap))          小市值
  3. lq_amihud (低流动性)  =  z(liquidity_amihud)        高Amihud=低流动性
  4. price_1m (短期动量)   =  z(ret_20d)                  20日收益
  5. SUE proxy (盈利意外)  =  z(yoy_eps_q)                YoY季度EPS变化

Composite: equal-weight z-score -> daily rank -> quintile long-short
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT = Path(__file__).resolve().parent.parent

# ── 时期 ──────────────────────────────────────────────
IS_START, IS_END = "2020-01-02", "2025-12-31"
OOS_START, OOS_END = "2026-01-05", "2026-07-01"

# ── 信号定义（名称, label, 方向）────────────────────
SIGNALS = [
    ("volume_1m", "缩量(vol_ma20/ma120)", -1),
    ("cap_signal", "小市值(log_market_cap)", -1),
    ("lq_amihud", "低流动性(Amihud)", 1),
    ("price_1m", "短期动量(ret_20d)", 1),
    ("sue_proxy", "盈利意外(yoy_eps_q)", 1),
]


def load_raw(start: str, end: str) -> pd.DataFrame:
    """Load + compute raw signals, return DataFrame with one row per (date, symbol)."""
    con = duckdb.connect()
    DATA = str(PROJECT / "data_cache")

    print("  行情...", flush=True)
    con.execute(f"""
        CREATE VIEW daily AS SELECT symbol, date::DATE d, volume, close, amount
        FROM read_parquet('{DATA}/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE date::DATE >= '{start}' AND date::DATE <= '{end}' AND close>0 AND volume>0
    """)

    print("  估值...", flush=True)
    con.execute(f"""
        CREATE VIEW val AS SELECT symbol, date::DATE d, market_cap
        FROM read_parquet('{DATA}/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True)
        WHERE date::DATE >= '{start}' AND date::DATE <= '{end}'
    """)

    print("  因子(consolidated_full)...", flush=True)
    con.execute(f"""
        CREATE VIEW fac AS SELECT symbol, date::DATE d, liquidity_amihud, yoy_eps_q
        FROM read_parquet('{DATA}/factors/consolidated_full/*/*.parquet', union_by_name=True)
        WHERE date::DATE >= '{start}' AND date::DATE <= '{end}'
    """)

    print("  SQL合并+窗口计算...", flush=True)
    con.execute("""
        CREATE VIEW merged AS
        SELECT d.symbol, d.d, d.volume, d.close, d.amount,
               v.market_cap,
               f.liquidity_amihud, f.yoy_eps_q,
               AVG(d.volume) OVER (PARTITION BY d.symbol ORDER BY d.d ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS vol_ma20,
               AVG(d.volume) OVER (PARTITION BY d.symbol ORDER BY d.d ROWS BETWEEN 119 PRECEDING AND CURRENT ROW) AS vol_ma120,
               d.close / NULLIF(LAG(d.close,20) OVER (PARTITION BY d.symbol ORDER BY d.d),0) - 1 AS ret_20d,
               LEAD(d.close,1) OVER (PARTITION BY d.symbol ORDER BY d.d) / NULLIF(d.close,0) - 1 AS ret_fwd_1d
        FROM daily d
        LEFT JOIN val v ON d.symbol=v.symbol AND d.d=v.d
        LEFT JOIN fac f ON d.symbol=f.symbol AND d.d=f.d
    """)

    df = con.execute("""
        SELECT * FROM merged
        WHERE ret_fwd_1d IS NOT NULL AND vol_ma20 IS NOT NULL AND vol_ma120 IS NOT NULL
    """).fetchdf()
    con.close()
    print(
        f"    -> {len(df):,} rows, {df.d.nunique()} dates, {df.symbol.nunique():,} stocks"
    )
    return df


def cross_sectional_z(arr: np.ndarray) -> np.ndarray:
    """Robust z-score, treating NaN/inf as 0."""
    arr = np.asarray(arr, dtype=np.float64)
    if np.all(np.isnan(arr)):
        return np.zeros(len(arr), dtype=np.float64)
    m = np.nanmean(arr)
    s = np.nanstd(arr)
    if not np.isfinite(s) or s < 1e-10:
        return np.zeros_like(arr)
    z = (arr - m) / s
    z[~np.isfinite(z)] = 0.0
    return z


def compute_composite(df: pd.DataFrame) -> pd.DataFrame:
    """Per date: compute 5 z-scores, eq-weight composite."""
    rows = []
    for _date, grp in df.groupby("d", sort=True):
        if len(grp) < 50:
            continue
        g = grp.copy()
        scores = []

        # 1. volume_1m: 缩量 = -z(log(vol_ma20/vol_ma120))
        ratio = np.log(
            np.maximum(g["vol_ma20"].values, 1e-10)
            / np.maximum(g["vol_ma120"].values, 1e-10)
        )
        scores.append(-cross_sectional_z(ratio))

        # 2. cap_signal: 小市值 = -z(log(market_cap))
        lcap = np.log(np.maximum(g["market_cap"].values, 1e-6))
        scores.append(-cross_sectional_z(lcap))

        # 3. lq_amihud: 低流动性 = z(amihud)
        ami = g["liquidity_amihud"].values.copy()
        ami[~np.isfinite(ami)] = np.nan
        scores.append(cross_sectional_z(ami))

        # 4. price_1m: 动量 = z(ret_20d)
        scores.append(cross_sectional_z(g["ret_20d"].values))

        # 5. SUE proxy: 盈利意外 = z(yoy_eps_q), 降权
        sue = g["yoy_eps_q"].values.copy()
        sue[~np.isfinite(sue)] = np.nan
        scores.append(cross_sectional_z(sue))

        # Weights: 前4个等权, SUE降权到1/3
        w = [1.0, 1.0, 1.0, 1.0, 1.0 / 3.0]
        composite = sum(w[i] * scores[i] for i in range(5)) / sum(w)

        g["composite"] = composite
        g["ret_fwd"] = g["ret_fwd_1d"]
        rows.append(
            g[
                [
                    "d",
                    "symbol",
                    "composite",
                    "ret_fwd",
                    "volume",
                    "market_cap",
                    "liquidity_amihud",
                    "ret_20d",
                    "yoy_eps_q",
                ]
            ]
        )

    result = pd.concat(rows, ignore_index=True)
    print(f"    -> {result.d.nunique()} dates, {len(result):,} rows")
    return result


def evaluate(signals: pd.DataFrame, label: str = "") -> dict:
    """IC/IR + quintile long-short."""
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")

    ics, ls_rets, q1_rets, q5_rets = [], [], [], []
    for _date, grp in signals.groupby("d", sort=True):
        if len(grp) < 50:
            continue
        c = grp["composite"].values
        r = grp["ret_fwd"].values
        ic, _ = spearmanr(c, r)
        ics.append(ic)

        q = pd.qcut(pd.Series(c).rank(method="first"), 5, labels=False)
        ls_rets.append(r[q == 4].mean() - r[q == 0].mean())
        q1_rets.append(r[q == 0].mean())
        q5_rets.append(r[q == 4].mean())

    ic_a = np.mean(ics)
    ic_s = np.std(ics)
    ir_v = ic_a / ic_s if ic_s > 0 else 0.0

    ls_m = np.mean(ls_rets) * 252
    ls_s = np.std(ls_rets) * np.sqrt(252)
    sr = ls_m / ls_s if ls_s > 0 else 0.0

    cum = np.cumsum(ls_rets)
    dd = float(np.max(np.maximum.accumulate(cum) - cum))

    res = {
        "strategy": label,
        "period": f"{signals.d.min()} -> {signals.d.max()}",
        "n_dates": len(ics),
        "mean_ic": round(float(ic_a), 4),
        "ic_ir": round(float(ir_v), 3),
        "ic_pos_pct": round(float(np.mean(np.array(ics) > 0)), 4),
        "ls_ann_return": round(float(ls_m), 6),
        "ls_sharpe": round(float(sr), 4),
        "ls_win_rate": round(float(np.mean(np.array(ls_rets) > 0)), 4),
        "ls_max_dd": round(float(dd), 6),
        "q1_ann_return": round(float(np.mean(q1_rets) * 252), 6),
        "q5_ann_return": round(float(np.mean(q5_rets) * 252), 6),
        "n_stocks_avg": int(round(np.mean([len(g) for _, g in signals.groupby("d")]))),
    }

    print(f"  Period:    {res['period']}")
    print(f"  Dates:     {res['n_dates']}  (avg {res['n_stocks_avg']:,} stocks/date)")
    print(
        f"  Mean IC:   {res['mean_ic']:.4f}  IR={res['ic_ir']:.3f}  {res['ic_pos_pct']:.1%} >0"
    )
    print(f"  LS Return: {res['ls_ann_return']:.2%}  Sharpe={res['ls_sharpe']:.3f}")
    print(f"  LS WinRte: {res['ls_win_rate']:.1%}  MaxDD={res['ls_max_dd']:.2%}")
    print(
        f"  Q1(short): {res['q1_ann_return']:.2%}  Q5(long): {res['q5_ann_return']:.2%}"
    )
    return res


def main():
    out_dir = PROJECT / "data_cache" / "temp" / "backtest"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("═══════════════════════════════════════════════")
    print("  5-Factor Composite Strategy")
    print("═══════════════════════════════════════════════")

    # ── In-Sample ──
    print("\n── IS (2020-2025) ──")
    t0 = time.time()
    d1 = load_raw(IS_START, IS_END)
    print("  Compute signals...", end=" ", flush=True)
    s1 = compute_composite(d1)
    print(f"  ({time.time() - t0:.0f}s)")
    r1 = evaluate(s1, "5-Factor IS")

    # ── Out-of-Sample ──
    print("\n── OOS (2026-H1) ──")
    t0 = time.time()
    d2 = load_raw(OOS_START, OOS_END)
    print("  Compute signals...", end=" ", flush=True)
    s2 = compute_composite(d2)
    print(f"  ({time.time() - t0:.0f}s)")
    r2 = evaluate(s2, "5-Factor OOS")

    # ── Full ──
    print("\n── Full (2020-2026H1) ──")
    t0 = time.time()
    d3 = load_raw(IS_START, OOS_END)
    print("  Compute signals...", end=" ", flush=True)
    s3 = compute_composite(d3)
    print(f"  ({time.time() - t0:.0f}s)")
    r3 = evaluate(s3, "5-Factor Full")

    result = {"in_sample": r1, "out_of_sample": r2, "full": r3}
    out_file = out_dir / "strategy_5factor_result.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_file}")
    return result


if __name__ == "__main__":
    main()
