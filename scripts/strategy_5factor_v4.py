#!/usr/bin/env python3
"""5-Factor Composite v4 — regime-conditional with CSI300 market state gating.

v3 used rolling 126d IC weights → killed ALL signal (IS IC 0.0004).
v4 uses regime detection from CSI300 to condition signal directions:
  NORMAL → v2 IS-proven directions (long small-cap + low-volume, short momentum)
  STRESS → halve exposure, flip cap to large-cap
  CRASH  → flip caps (large) + mom (momentum), keep low-volume defense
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


def cross_z(arr, min_obs=30):
    arr = np.asarray(arr, dtype=np.float64)
    good = np.isfinite(arr)
    if good.sum() < min_obs:
        return np.zeros(len(arr), dtype=np.float64)
    m, s = np.nanmean(arr), np.nanstd(arr)
    if not np.isfinite(s) or s < 1e-10:
        return np.zeros(len(arr), dtype=np.float64)
    z = (arr - m) / s
    z[~np.isfinite(z)] = 0.0
    return z


def load_index_data(start, end):
    """Load CSI300 + CSI500 for regime detection."""
    con = duckdb.connect()
    idx = con.execute(f"""
        SELECT index_code, date::DATE d, close
        FROM read_parquet('{DATA}/market_data/daily/index_daily/**/*.parquet', union_by_name=True)
        WHERE index_code IN ('000300.SH', '000905.SH')
          AND date::DATE >= '{start}' AND date::DATE <= '{end}'
        ORDER BY index_code, d
    """).fetchdf()
    con.close()
    # Pivot to columns
    piv = idx.pivot_table(index="d", columns="index_code", values="close")
    piv.columns = (
        ["csi500", "csi300"] if "000300.SH" in piv.columns else list(piv.columns)
    )
    piv = piv.reset_index().sort_values("d")
    # Compute regime signals
    piv["csi300_ma60"] = piv["csi300"].rolling(60, min_periods=20).mean()
    piv["csi300_r20"] = piv["csi300"].pct_change(20)
    piv["csi300_above_ma60"] = piv["csi300"] > piv["csi300_ma60"]
    piv["csi500_r20"] = piv["csi500"].pct_change(20)
    return piv


def detect_regime(row):
    """Map a date's index data to NORMAL/STRESS/CRASH."""
    if pd.isna(row.get("csi300_r20")) or pd.isna(row.get("csi300_above_ma60")):
        return "NORMAL"
    r20 = row["csi300_r20"]
    above_ma60 = row["csi300_above_ma60"]
    if r20 < -0.05:
        return "CRASH"
    if r20 < -0.03 or not above_ma60:
        return "STRESS"
    return "NORMAL"


def load_period(start, end):
    """Load stock data + pre-compute OHLCV signals + index data for regime detection."""
    con = duckdb.connect()

    # Stock daily
    con.execute(f"""
        CREATE VIEW daily AS
        SELECT symbol, date::DATE d, volume, close, amount
        FROM read_parquet('{DATA}/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE date::DATE >= '{start}' AND date::DATE <= '{end}' AND close>0 AND volume>0
    """)

    # Market cap
    con.execute(f"""
        CREATE VIEW val AS
        SELECT symbol, date::DATE d, market_cap
        FROM read_parquet('{DATA}/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True)
        WHERE date::DATE >= '{start}' AND date::DATE <= '{end}'
    """)

    # Merge + compute window signals
    df = con.execute("""
        SELECT d.symbol, d.d, d.volume, d.close, d.amount,
               v.market_cap,
               AVG(d.volume) OVER (PARTITION BY d.symbol ORDER BY d.d ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS vol_ma20,
               AVG(d.volume) OVER (PARTITION BY d.symbol ORDER BY d.d ROWS BETWEEN 119 PRECEDING AND CURRENT ROW) AS vol_ma120,
               d.close / NULLIF(LAG(d.close,20) OVER (PARTITION BY d.symbol ORDER BY d.d),0)-1 AS ret_20d,
               LEAD(d.close,1) OVER (PARTITION BY d.symbol ORDER BY d.d)/NULLIF(d.close,0)-1 AS ret_fwd
        FROM daily d
        LEFT JOIN val v ON d.symbol=v.symbol AND d.d=v.d
        WHERE d.volume > 0 AND d.close > 0
    """).fetchdf()
    con.close()

    # Load index data for regime detection
    idx = load_index_data(start, end)

    return df, idx


def compute_signals(df, idx):
    """Compute z-scores per date, conditioned on market regime."""
    print("  Computing regime-conditioned signals...", flush=True)

    # Build regime lookup per date
    regime_map = {}
    for _, row in idx.iterrows():
        regime_map[row["d"]] = detect_regime(row)

    # Regime signal multipliers
    REGIME_MULT = {
        "NORMAL": {"volume": +1.0, "cap": +1.0, "mom": -1.0},
        "STRESS": {"volume": +0.5, "cap": -0.5, "mom": +0.5},
        "CRASH": {"volume": +0.8, "cap": -1.0, "mom": +1.0},
    }

    sig_dfs = []
    reg_counts = {"NORMAL": 0, "STRESS": 0, "CRASH": 0}

    for date, grp in df.groupby("d", sort=True):
        if len(grp) < 80:
            continue

        regime = regime_map.get(date, "NORMAL")
        reg_counts[regime] += 1
        mult = REGIME_MULT[regime]

        g = grp.copy()

        # Raw z-scores (no direction flip yet)
        z_volume = -cross_z(
            np.log(np.maximum(g["vol_ma20"], 1e-10) / np.maximum(g["vol_ma120"], 1e-10))
        )
        z_cap = -cross_z(np.log(np.maximum(g["market_cap"].values, 1e-6)))
        z_mom = cross_z(g["ret_20d"].values)

        # Apply regime-conditioned multipliers
        g["z_volume"] = z_volume * mult["volume"]
        g["z_cap"] = z_cap * mult["cap"]
        g["z_mom"] = z_mom * mult["mom"]

        # Equal-weight composite
        g["composite"] = (g["z_volume"] + g["z_cap"] + g["z_mom"]) / 3.0

        sig_dfs.append(g[["d", "symbol", "composite", "ret_fwd"]])

    result = pd.concat(sig_dfs, ignore_index=True)
    print(
        f"    Regime mix: NORMAL={reg_counts['NORMAL']} STRESS={reg_counts['STRESS']} CRASH={reg_counts['CRASH']}",
        flush=True,
    )
    print(f"    {result.d.nunique()} dates, {len(result):,} rows", flush=True)
    return result


def evaluate(signals, label=""):
    """IC + quintile long-short with vol scaling."""
    ics, ls_rets = [], []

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

    ic_a, ic_s = np.mean(ics), np.std(ics)
    ir_v = ic_a / ic_s if ic_s > 0 else 0.0
    ls_arr = np.array(ls_rets)

    # Vol scaling
    vol = pd.Series(ls_arr).rolling(20, min_periods=5).std().values
    vol_target = 0.01 / np.sqrt(252)
    scale = np.clip(vol_target / np.maximum(vol, 1e-10), 0.0, 3.0)
    ls_scaled = ls_arr * scale

    ls_m = np.nanmean(ls_scaled) * 252
    ls_s = np.nanstd(ls_scaled) * np.sqrt(252)
    sr = ls_m / ls_s if ls_s > 0 else 0.0
    ls_ann_raw = np.nanmean(ls_arr) * 252
    sr_raw = (
        ls_ann_raw / (np.nanstd(ls_arr) * np.sqrt(252))
        if np.nanstd(ls_arr) > 0
        else 0.0
    )
    cum = np.nancumsum(ls_scaled)
    dd = float(np.max(np.maximum.accumulate(cum) - cum))

    # Q1/Q5 returns (raw)
    q1_ls, q5_ls = [], []
    for _date, grp in signals.groupby("d", sort=True):
        if len(grp) < 80:
            continue
        c = grp["composite"].values
        r = grp["ret_fwd"].values
        if np.std(c) < 1e-10:
            continue
        q = pd.qcut(pd.Series(c).rank(method="first"), 5, labels=False)
        q1_ls.append(r[q == 0].mean())
        q5_ls.append(r[q == 4].mean())

    dates_str = f"{signals.d.min().strftime('%Y-%m-%d')} → {signals.d.max().strftime('%Y-%m-%d')}"
    print(f"\n{'=' * 55}")
    print(f"  {label}")
    print(f"{'=' * 55}")
    print(f"  Period:  {dates_str}")
    print(f"  Dates:   {len(ics)}")
    print(f"  Mean IC: {ic_a:.4f}  IR={ir_v:.3f}  {(np.array(ics) > 0).mean():.1%} >0")
    print(f"  LS Scaled Ann: {ls_m:.2%}  Sharpe={sr:.3f}")
    print(f"  LS Raw Ann:    {ls_ann_raw:.2%}  Raw Sharpe={sr_raw:.3f}")
    print(f"  LS WinRate: {(np.array(ls_rets) > 0).mean():.1%}  MaxDD={dd:.2%}")
    print(
        f"  Q1(short): {np.nanmean(q1_ls) * 252:.2%}  Q5(long): {np.nanmean(q5_ls) * 252:.2%}"
    )

    return {
        "strategy": label,
        "period": dates_str,
        "n_dates": len(ics),
        "mean_ic": round(float(ic_a), 4),
        "ic_ir": round(float(ir_v), 3),
        "ic_pos_pct": round(float((np.array(ics) > 0).mean()), 4),
        "ls_ann_scaled": round(float(ls_m), 6),
        "ls_sharpe_scaled": round(float(sr), 4),
        "ls_ann_raw": round(float(ls_ann_raw), 6),
        "ls_sharpe_raw": round(float(sr_raw), 4),
        "ls_win_rate": round(float((np.array(ls_rets) > 0).mean()), 4),
        "ls_max_dd": round(float(dd), 6),
        "q1_ann_return": round(float(np.nanmean(q1_ls) * 252), 6),
        "q5_ann_return": round(float(np.nanmean(q5_ls) * 252), 6),
    }


def main():
    out_dir = PROJECT / "data_cache" / "temp" / "backtest"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("════════════════════════════════════════════════════")
    print("  5-Factor v4 — regime-conditional (CSI300 gating)")
    print("════════════════════════════════════════════════════\n")

    t0 = time.time()

    # Load all data
    print("Loading data (stocks + CSI300)...", flush=True)
    df_all, idx_all = load_period(IS_START, OOS_END)

    # Split IS/OOS signals (compute signals per period to isolate regime detection)
    df_is = df_all[df_all["d"] <= IS_END].copy()
    idx_is = idx_all[idx_all["d"] <= IS_END].copy()
    df_oos = df_all[df_all["d"] >= OOS_START].copy()
    idx_oos = idx_all[idx_all["d"] >= OOS_START].copy()
    del df_all, idx_all

    # Compute signals per period
    sig_is = compute_signals(df_is, idx_is)
    del df_is, idx_is
    r_is = evaluate(sig_is, "IS (2020-2025)")

    sig_oos = compute_signals(df_oos, idx_oos)
    del df_oos, idx_oos
    r_oos = evaluate(sig_oos, "OOS (2026-H1)")

    result = {"in_sample": r_is, "out_of_sample": r_oos}
    out_file = out_dir / "strategy_5factor_v4_result.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_file}  ({time.time() - t0:.0f}s)")
    print("Done!")


if __name__ == "__main__":
    main()
