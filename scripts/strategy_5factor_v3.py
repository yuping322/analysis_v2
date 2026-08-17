#!/usr/bin/env python3
"""5-Factor Composite v3 — rolling IC-weighted with volatility scaling.

Key innovations over v2:
1. Rolling 6-month IC window for each signal → adaptive directions
2. IC magnitude as weights (not just sign)
3. Volatility scaling at portfolio level
4. Drops redundant size_signal (correlated 0.9+ with cap_signal)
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

ROLL_WINDOW = 126  # 6 months of trading days


def cross_z(arr):
    arr = np.asarray(arr, dtype=np.float64)
    good = np.isfinite(arr)
    if good.sum() < 50:
        return np.zeros(len(arr), dtype=np.float64)
    m, s = np.nanmean(arr), np.nanstd(arr)
    if not np.isfinite(s) or s < 1e-10:
        return np.zeros(len(arr), dtype=np.float64)
    z = (arr - m) / s
    z[~np.isfinite(z)] = 0.0
    return z


def load_period(start, end):
    con = duckdb.connect()
    print(f"  Loading {start} → {end}...", flush=True)
    con.execute(f"""
        CREATE VIEW daily AS
        SELECT symbol, date::DATE d, volume, close, amount
        FROM read_parquet('{DATA}/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE date::DATE >= '{start}' AND date::DATE <= '{end}' AND close>0 AND volume>0
    """)
    con.execute(f"""
        CREATE VIEW val AS
        SELECT symbol, date::DATE d, market_cap, circulating_market_cap as circ_market_cap
        FROM read_parquet('{DATA}/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True)
        WHERE date::DATE >= '{start}' AND date::DATE <= '{end}'
    """)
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
        SELECT * FROM merged WHERE ret_fwd IS NOT NULL AND vol_ma20 IS NOT NULL AND vol_ma120 IS NOT NULL
    """).fetchdf()
    con.close()
    print(
        f"    {len(df):,} rows, {df.d.nunique()} dates, {df.symbol.nunique():,} stocks",
        flush=True,
    )
    return df


def compute_signals(df):
    """Compute raw z-scores for each signal (no direction flips)."""
    print("  Computing signals...", flush=True)
    sig_dfs = []
    for _date, grp in df.groupby("d", sort=True):
        if len(grp) < 80:
            continue
        g = grp.copy()
        g["z_volume"] = -cross_z(
            np.log(np.maximum(g["vol_ma20"], 1e-10) / np.maximum(g["vol_ma120"], 1e-10))
        )
        g["z_cap"] = -cross_z(np.log(np.maximum(g["market_cap"].values, 1e-6)))
        g["z_mom"] = cross_z(g["ret_20d"].values)
        sig_dfs.append(g[["d", "symbol", "z_volume", "z_cap", "z_mom", "ret_fwd"]])
    result = pd.concat(sig_dfs, ignore_index=True)
    print(f"    {result.d.nunique()} dates, {len(result):,} rows", flush=True)
    return result


def rolling_ic_weighted_composite(sig, window=ROLL_WINDOW):
    """Compute adaptive composite using rolling IC weights.

    For each date, estimate each signal's IC over the trailing `window` days,
    then weight signals by their IC magnitude (winsorized, no sign flip).
    """
    sig = sig.copy()
    dates = sorted(sig["d"].unique())
    print(f"  Building rolling IC weights ({window}d window)...", flush=True)
    signal_cols = ["z_volume", "z_cap", "z_mom"]

    # Pre-compute per-date IC contributions
    ic_history = {s: [] for s in signal_cols}
    date_history = []
    composites = []

    for i, date in enumerate(dates):
        grp = sig[sig["d"] == date]
        ret = grp["ret_fwd"].values

        # Current-day IC (used for history, not for current weight)
        day_ics = {}
        for s in signal_cols:
            vals = grp[s].values
            if np.std(vals) > 1e-10:
                ic, _ = spearmanr(vals, ret)
                day_ics[s] = ic if np.isfinite(ic) else 0.0
            else:
                day_ics[s] = 0.0

        ic_history["z_volume"].append(day_ics["z_volume"])
        ic_history["z_cap"].append(day_ics["z_cap"])
        ic_history["z_mom"].append(day_ics["z_mom"])
        date_history.append(date)

        # Use rolling window IC to weight (need at least window/2 days of history)
        if i < max(window // 2, 20):
            # Not enough history yet: equal weight
            w = dict.fromkeys(signal_cols, 1.0)
        else:
            roll_start = max(0, i - window)
            w = {}
            for s in signal_cols:
                recent_ics = ic_history[s][roll_start:i]
                mean_ic = np.mean(recent_ics) if recent_ics else 0.0
                # Use IC magnitude as weight, clamp to [0.2, 3.0]
                w[s] = float(np.clip(abs(mean_ic) * 100, 0.2, 3.0))

        # Build composite
        weighted_sum = sum(w[s] * grp[s].values for s in signal_cols)
        total_w = sum(w.values())
        composite = (
            weighted_sum / total_w if total_w > 0 else grp["z_volume"].values * 0
        )

        assert len(composite) == len(grp)
        grp_out = grp[["d", "symbol", "ret_fwd"]].copy()
        grp_out["composite"] = composite
        composites.append(grp_out)

    result = pd.concat(composites, ignore_index=True)

    # Print final IC weights
    for s in signal_cols:
        final_ic = np.mean(ic_history[s][-60:]) if len(ic_history[s]) >= 60 else 0
        print(
            f"    {s:15s}  last-60d IC={final_ic:+.4f}  last weight={w.get(s, 0):.2f}"
        )

    return result


def evaluate(signals, label=""):
    """IC/IR + quintile long-short with vol scaling."""
    ics, ls_rets, q1_rets, q5_rets = [], [], [], []

    for _date, grp in signals.groupby("d", sort=True):
        if len(grp) < 80:
            continue
        c = grp["composite"].values
        r = grp["ret_fwd"].values
        if np.std(c) < 1e-10:
            continue
        ic, _ = spearmanr(c, r)
        if not np.isfinite(ic):
            continue
        ics.append(ic)
        q = pd.qcut(pd.Series(c).rank(method="first"), 5, labels=False)
        ls_rets.append(r[q == 4].mean() - r[q == 0].mean())
        q1_rets.append(r[q == 0].mean())
        q5_rets.append(r[q == 4].mean())

    ic_a, ic_s = np.mean(ics), np.std(ics)
    ir_v = ic_a / ic_s if ic_s > 0 else 0.0

    # Vol scaling: scale daily LS returns by trailing 20d vol
    ls_arr = np.array(ls_rets)
    vol = pd.Series(ls_arr).rolling(20, min_periods=5).std().values
    vol_target = 0.01 / np.sqrt(252)  # target daily vol ~0.063%
    scale = np.clip(vol_target / np.maximum(vol, 1e-10), 0.0, 3.0)
    ls_scaled = ls_arr * scale

    ls_m = np.nanmean(ls_scaled) * 252
    ls_s = np.nanstd(ls_scaled) * np.sqrt(252)
    sr = ls_m / ls_s if ls_s > 0 else 0.0
    cum = np.nancumsum(ls_scaled)
    dd = float(np.max(np.maximum.accumulate(cum) - cum))

    print(f"\n{'=' * 55}")
    print(f"  {label}")
    print(f"{'=' * 55}")
    print(
        f"  Period:  {signals.d.min().strftime('%Y-%m-%d')} → {signals.d.max().strftime('%Y-%m-%d')}"
    )
    print(f"  Dates:   {len(ics)}")
    print(f"  Mean IC: {ic_a:.4f}  IR={ir_v:.3f}  {(np.array(ics) > 0).mean():.1%} >0")
    print(f"  LS Scaled Ann: {ls_m:.2%}  Sharpe={sr:.3f}")
    print(
        f"  LS WinRate: {(np.array(ls_rets) > 0).mean():.1%}  Raw Sharpe={np.mean(ls_rets) / np.std(ls_rets) * np.sqrt(252) if np.std(ls_rets) > 0 else 0:.3f}"
    )
    print(f"  MaxDD={dd:.2%}")
    print(
        f"  Q1(short): {np.nanmean(q1_rets) * 252:.2%}  Q5(long): {np.nanmean(q5_rets) * 252:.2%}"
    )

    return {
        "strategy": label,
        "period": f"{signals.d.min().strftime('%Y-%m-%d')} → {signals.d.max().strftime('%Y-%m-%d')}",
        "n_dates": len(ics),
        "mean_ic": round(float(ic_a), 4),
        "ic_ir": round(float(ir_v), 3),
        "ic_pos_pct": round(float((np.array(ics) > 0).mean()), 4),
        "ls_ann_return": round(float(np.mean(ls_rets) * 252), 6),
        "ls_sharpe_raw": round(
            float(np.mean(ls_rets) / np.std(ls_rets) * np.sqrt(252))
            if np.std(ls_rets) > 0
            else 0,
            4,
        ),
        "ls_ann_scaled": round(float(ls_m), 6),
        "ls_sharpe_scaled": round(float(sr), 4),
        "ls_win_rate": round(float((np.array(ls_rets) > 0).mean()), 4),
        "ls_max_dd": round(float(dd), 6),
        "q1_ann_return": round(float(np.nanmean(q1_rets) * 252), 6),
        "q5_ann_return": round(float(np.nanmean(q5_rets) * 252), 6),
    }


def main():
    out_dir = PROJECT / "data_cache" / "temp" / "backtest"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("═══════════════════════════════════════════════")
    print("  5-Factor v3 — rolling IC weights + vol scaling")
    print("═══════════════════════════════════════════════\n")

    t0 = time.time()

    # Load once, split
    df_all = load_period(IS_START, OOS_END)
    sig_all = compute_signals(df_all)
    del df_all

    # IS
    sig_is = sig_all[sig_all["d"] <= IS_END]
    comp_is = rolling_ic_weighted_composite(sig_is)
    r_is = evaluate(comp_is, "IS (2020-2025)")

    # OOS
    sig_oos = sig_all[sig_all["d"] >= OOS_START]
    comp_oos = rolling_ic_weighted_composite(sig_oos)
    r_oos = evaluate(comp_oos, "OOS (2026-H1)")

    # Full
    comp_full = rolling_ic_weighted_composite(sig_all)
    r_full = evaluate(comp_full, "Full (2020-2026H1)")

    result = {"in_sample": r_is, "out_of_sample": r_oos, "full": r_full}
    out_file = out_dir / "strategy_5factor_v3_result.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_file}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
