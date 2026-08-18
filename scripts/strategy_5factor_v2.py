#!/usr/bin/env python3
"""5-Factor Composite v2 — data-driven signal directions + robust z-score composite.

Each signal is computed from raw data (stock_daily + stock_valuation only).
No dependency on consolidated_full parquet (avoids schema drift issues).
Ignores SUE for now (no financial data in cache).

For each signal, determine actual IC direction from IS period, then build composite.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
PROJECT = Path(__file__).resolve().parent.parent
DATA = str(PROJECT / "data_cache")

IS_START, IS_END = "2020-01-02", "2025-12-31"
OOS_START, OOS_END = "2026-01-05", "2026-07-01"

# ── 4 signals computed purely from raw data ──
SIGNAL_DEFS = {
    "volume_signal": {
        "label": "volume_signal (低量: -z(log(vol_ma20/vol_ma120)))",
        "compute": lambda g: (
            -cross_z(
                np.log(
                    np.maximum(g["vol_ma20"], 1e-10) / np.maximum(g["vol_ma120"], 1e-10)
                )
            )
        ),
    },
    "cap_signal": {
        "label": "cap_signal (低成交额: -z(log(market_cap)))",
        "compute": lambda g: -cross_z(np.log(np.maximum(g["market_cap"].values, 1e-6))),
    },
    "mom_signal": {
        "label": "mom_signal (20d回报: z(ret_20d))",
        "compute": lambda g: cross_z(g["ret_20d"].values),
    },
    "size_signal": {
        "label": "size_signal (流通市值: -z(log(circ_market_cap)))",
        "compute": lambda g: (
            -cross_z(np.log(np.maximum(g["circ_market_cap"].values, 1e-6)))
        ),
    },
}


def cross_z(arr):
    """Robust cross-sectional z-score."""
    arr = np.asarray(arr, dtype=np.float64)
    good = np.isfinite(arr)
    if good.sum() < 30:
        return np.zeros(len(arr), dtype=np.float64)
    m = np.nanmean(arr)
    s = np.nanstd(arr)
    if not np.isfinite(s) or s < 1e-10:
        return np.zeros(len(arr), dtype=np.float64)
    z = (arr - m) / s
    z[~np.isfinite(z)] = 0.0
    return z


def load_period(start, end):
    """Load stock_daily + stock_valuation for a period, compute window signals."""
    con = duckdb.connect()
    print(f"  Loading {start} → {end}...", flush=True)

    # OHLCV
    con.execute(f"""
        CREATE VIEW daily AS
        SELECT symbol, date::DATE d, volume, close, amount
        FROM read_parquet('{DATA}/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE date::DATE >= '{start}' AND date::DATE <= '{end}' AND close>0 AND volume>0
    """)

    # Market cap
    con.execute(f"""
        CREATE VIEW val AS
        SELECT symbol, date::DATE d, market_cap, circulating_market_cap as circ_market_cap
        FROM read_parquet('{DATA}/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True)
        WHERE date::DATE >= '{start}' AND date::DATE <= '{end}'
    """)

    # Merged with windows
    con.execute("""
        CREATE VIEW merged AS
        SELECT d.symbol, d.d, d.volume, d.close, d.amount,
               v.market_cap, v.circ_market_cap,
               AVG(d.volume) OVER (PARTITION BY d.symbol ORDER BY d.d ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS vol_ma20,
               AVG(d.volume) OVER (PARTITION BY d.symbol ORDER BY d.d ROWS BETWEEN 119 PRECEDING AND CURRENT ROW) AS vol_ma120,
               d.close / NULLIF(LAG(d.close,20) OVER (PARTITION BY d.symbol ORDER BY d.d),0)-1 AS ret_20d,
               LEAD(d.close,1) OVER (PARTITION BY d.symbol ORDER BY d.d)/NULLIF(d.close,0)-1 AS ret_fwd
        FROM daily d
        LEFT JOIN val v ON d.symbol=v.symbol AND d.d=v.d
    """)

    df = con.execute("""
        SELECT * FROM merged
        WHERE ret_fwd IS NOT NULL AND vol_ma20 IS NOT NULL AND vol_ma120 IS NOT NULL
    """).fetchdf()
    con.close()
    print(
        f"    {len(df):,} rows, {df.d.nunique()} dates, {df.symbol.nunique():,} stocks",
        flush=True,
    )
    return df


def estimate_directions(df, defs):
    """Estimate IC direction for each signal from the data."""
    print("  Estimating signal directions from IS data...", flush=True)
    dirs = {}
    for name, d in defs.items():
        ics = []
        for _date, grp in df.groupby("d", sort=True):
            if len(grp) < 80:
                continue
            sig = d["compute"](grp)
            ret = grp["ret_fwd"].values
            if np.std(sig) < 1e-8:
                continue
            ic, _ = spearmanr(sig, ret)
            if np.isfinite(ic):
                ics.append(ic)
        mean_ic = np.mean(ics)
        dirs[name] = {
            "mean_ic": mean_ic,
            "ic_ir": mean_ic / np.std(ics) if np.std(ics) > 0 else 0,
            "direction": 1 if mean_ic > 0 else -1,
        }
        print(
            f"    {d['label']:45s} IC={mean_ic:+.4f}  dir={'+' if dirs[name]['direction'] > 0 else '-'}"
        )
    return dirs


def compute_composite(df, defs, dirs):
    """Compute equal-weight composite with learned directions."""
    rows = []
    for _date, grp in df.groupby("d", sort=True):
        if len(grp) < 80:
            continue
        scores = []
        for name, d in defs.items():
            sig = d["compute"](grp)
            if dirs[name]["direction"] < 0:
                sig = -sig
            scores.append(sig)
        # Equal weight
        composite = np.mean(scores, axis=0)
        grp_out = grp.copy()
        grp_out["composite"] = composite
        rows.append(grp_out[["d", "symbol", "composite", "ret_fwd"]])
    return pd.concat(rows, ignore_index=True)


def evaluate(signals, label=""):
    """IC/IR + quintile long-short."""
    ics, ls_rets, q1_rets, q5_rets = [], [], [], []
    for _date, grp in signals.groupby("d", sort=True):
        if len(grp) < 80:
            continue
        c = grp["composite"].values
        r = grp["ret_fwd"].values
        if np.std(c) < 1e-10:
            continue
        ic, _ = spearmanr(c, r)
        if np.isfinite(ic):
            ics.append(ic)
            q = pd.qcut(pd.Series(c).rank(method="first"), 5, labels=False)
            ls_rets.append(r[q == 4].mean() - r[q == 0].mean())
            q1_rets.append(r[q == 0].mean())
            q5_rets.append(r[q == 4].mean())

    ic_a, ic_s = np.mean(ics), np.std(ics)
    ir_v = ic_a / ic_s if ic_s > 0 else 0.0
    ls_m = np.mean(ls_rets) * 252
    ls_s = np.std(ls_rets) * np.sqrt(252)
    sr = ls_m / ls_s if ls_s > 0 else 0.0
    cum = np.cumsum(ls_rets)
    dd = float(np.max(np.maximum.accumulate(cum) - cum))

    print(f"\n{'=' * 55}")
    print(f"  {label}")
    print(f"{'=' * 55}")
    print(
        f"  Period:  {signals.d.min().strftime('%Y-%m-%d')} → {signals.d.max().strftime('%Y-%m-%d')}"
    )
    print(f"  Dates:   {len(ics)}")
    print(f"  Mean IC: {ic_a:.4f}  IR={ir_v:.3f}  {(np.array(ics) > 0).mean():.1%} >0")
    print(
        f"  LS Ann:  {ls_m:.2%}  Sharpe={sr:.3f}  WinRate={(np.array(ls_rets) > 0).mean():.1%}  MaxDD={dd:.2%}"
    )
    print(
        f"  Q1(short): {np.mean(q1_rets) * 252:.2%}  Q5(long): {np.mean(q5_rets) * 252:.2%}"
    )

    return {
        "strategy": label,
        "period": f"{signals.d.min().strftime('%Y-%m-%d')} → {signals.d.max().strftime('%Y-%m-%d')}",
        "n_dates": len(ics),
        "mean_ic": round(float(ic_a), 4),
        "ic_ir": round(float(ir_v), 3),
        "ic_pos_pct": round(float((np.array(ics) > 0).mean()), 4),
        "ls_ann_return": round(float(ls_m), 6),
        "ls_sharpe": round(float(sr), 4),
        "ls_win_rate": round(float((np.array(ls_rets) > 0).mean()), 4),
        "ls_max_dd": round(float(dd), 6),
        "q1_ann_return": round(float(np.mean(q1_rets) * 252), 6),
        "q5_ann_return": round(float(np.mean(q5_rets) * 252), 6),
    }


def main():
    out_dir = PROJECT / "data_cache" / "temp" / "backtest"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("═══════════════════════════════════════════════")
    print("  5-Factor Composite Strategy v2 (data-driven)")
    print("═══════════════════════════════════════════════\n")

    # Step 1: Load IS data and learn signal directions
    df_is = load_period(IS_START, IS_END)
    dirs = estimate_directions(df_is, SIGNAL_DEFS)
    print()

    # Step 2: Build composite for IS
    sig_is = compute_composite(df_is, SIGNAL_DEFS, dirs)
    r_is = evaluate(sig_is, "IS (2020-2025)")

    # Step 3: OOS
    df_oos = load_period(OOS_START, OOS_END)
    sig_oos = compute_composite(df_oos, SIGNAL_DEFS, dirs)
    r_oos = evaluate(sig_oos, "OOS (2026-H1)")

    # Step 4: Full
    df_full = load_period(IS_START, OOS_END)
    sig_full = compute_composite(df_full, SIGNAL_DEFS, dirs)
    r_full = evaluate(sig_full, "Full (2020-2026H1)")

    # Save
    result = {
        "signal_directions": dirs, "in_sample": r_is, "out_of_sample": r_oos, "full": r_full
    }
    out_file = out_dir / "strategy_5factor_v2_result.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_file}")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\nTotal: {time.time() - t0:.0f}s")
