#!/usr/bin/env python3
"""Diagnose per-signal IC in IS vs OOS + test CSI500/300 regime approach."""

from __future__ import annotations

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
        return np.zeros(len(arr))
    m, s = np.nanmean(arr), np.nanstd(arr)
    if not np.isfinite(s) or s < 1e-10:
        return np.zeros(len(arr))
    z = (arr - m) / s
    z[~np.isfinite(z)] = 0.0
    return z


def load_all(s, e):
    con = duckdb.connect()
    df = con.execute(f"""
        SELECT d.symbol, d.d, d.close,
               AVG(d.volume) OVER (PARTITION BY d.symbol ORDER BY d.d ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS vol_ma20,
               AVG(d.volume) OVER (PARTITION BY d.symbol ORDER BY d.d ROWS BETWEEN 119 PRECEDING AND CURRENT ROW) AS vol_ma120,
               v.market_cap,
               d.close / NULLIF(LAG(d.close,20) OVER (PARTITION BY d.symbol ORDER BY d.d),0)-1 AS ret_20d,
               LEAD(d.close,1) OVER (PARTITION BY d.symbol ORDER BY d.d)/NULLIF(d.close,0)-1 AS ret_fwd
        FROM (SELECT * FROM read_parquet('{DATA}/market_data/daily/stock_daily/**/*.parquet', union_by_name=True) WHERE date::DATE>='{s}' AND date::DATE<='{e}' AND close>0 AND volume>0) d
        LEFT JOIN (SELECT * FROM read_parquet('{DATA}/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True) WHERE date::DATE>='{s}' AND date::DATE<='{e}') v
        ON d.symbol=v.symbol AND d.date::DATE=v.date::DATE
    """).fetchdf()
    # Load CSI500/300 ratio
    idx = (
        con.execute(f"""
        SELECT date::DATE as d, close FROM read_parquet('{DATA}/market_data/daily/index_daily/**/*.parquet', union_by_name=True)
        WHERE index_code='000300.SH' AND date::DATE>='{s}' AND date::DATE<='{e}'
    """)
        .fetchdf()
        .rename(columns={"close": "csi300"})
    )
    idx2 = (
        con.execute(f"""
        SELECT date::DATE as d, close FROM read_parquet('{DATA}/market_data/daily/index_daily/**/*.parquet', union_by_name=True)
        WHERE index_code='000905.SH' AND date::DATE>='{s}' AND date::DATE<='{e}'
    """)
        .fetchdf()
        .rename(columns={"close": "csi500"})
    )
    idx = idx.merge(idx2, on="d")
    idx["ratio"] = idx["csi500"] / idx["csi300"]
    idx["ratio_r20"] = idx["ratio"].pct_change(20)
    idx["csi500_r20"] = idx["csi500"].pct_change(20)
    idx["csi300_r20"] = idx["csi300"].pct_change(20)
    con.close()
    return df, idx


def per_signal_diagnosis(df, idx, label=""):
    """For each signal, compute IS and OOS IC."""
    sig_info = {
        "volume_raw": (-1, "z(log(vol_ma20/vol_ma120)) [neg = low vol long]"),
        "cap_raw": (-1, "z(log(market_cap)) [neg = small cap long]"),
        "mom_raw": (1, "z(ret_20d) [pos = momentum long, neg = reversal]"),
    }

    rows = []
    for date, grp in df.groupby("d", sort=True):
        if len(grp) < 80:
            continue
        r = grp["ret_fwd"].values
        v = -cross_z(
            np.log(
                np.maximum(grp["vol_ma20"], 1e-10) / np.maximum(grp["vol_ma120"], 1e-10)
            )
        )
        c = -cross_z(np.log(np.maximum(grp["market_cap"].values, 1e-6)))
        m = cross_z(grp["ret_20d"].values)
        dv = {}
        dc = {}
        dm = {}
        for arr, key in [(v, "vol"), (c, "cap"), (m, "mom")]:
            if np.std(arr) > 1e-10:
                ic, _ = spearmanr(arr, r)
                dv[key] = ic if np.isfinite(ic) else 0.0
            else:
                dv[key] = 0.0
        rows.append({**dv, **dc, **dm, "date": date})

    sig_df = pd.DataFrame(rows)

    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")

    # Per-signal IC
    for sig in ["vol", "cap", "mom"]:
        ics = sig_df[sig].dropna().values
        ic_a, ic_s = np.mean(ics), np.std(ics)
        ir = ic_a / ic_s if ic_s > 0 else 0
        print(
            f"  {sig:>8s}: IC={ic_a:+.4f}  IR={ir:+.3f}  {(ics > 0).mean():.0%}>0  n={len(ics)}"
        )

    # Individual signal strategies
    for name, (sign, _desc) in [
        ("vol_solo", (-1, "neg=low_vol")),
        ("cap_solo", (-1, "neg=small_cap")),
        ("mom_solo", (1, "pos=momentum")),
    ]:
        col = {"vol_solo": "vol", "cap_solo": "cap", "mom_solo": "mom"}[name]
        sig_vals = sig_df[col].values * sign
        # Rank IC test
        ic, _ = spearmanr(sig_vals, sig_df["vol"].values)  # just a test
        ics = []
        for date, grp in df.groupby("d", sort=True):
            if len(grp) < 80:
                continue
            v2 = -cross_z(
                np.log(
                    np.maximum(grp["vol_ma20"], 1e-10)
                    / np.maximum(grp["vol_ma120"], 1e-10)
                )
            )
            c2 = -cross_z(np.log(np.maximum(grp["market_cap"].values, 1e-6)))
            m2 = cross_z(grp["ret_20d"].values)
            vals = {"vol_solo": v2, "cap_solo": c2, "mom_solo": m2}[name]
            r2 = grp["ret_fwd"].values
            if np.std(vals) > 1e-10:
                ic2, _ = spearmanr(vals, r2)
                ics.append(ic2 if np.isfinite(ic2) else 0.0)
        ic_a = np.mean(ics)
        ir = ic_a / np.std(ics) if np.std(ics) > 0 else 0
        ls = (np.array(ics) > 0).mean()
        print(f"  {name:>10s}: IC={ic_a:+.4f} IR={ir:+.3f} {ls:.0%}>0")

    return sig_df


def test_regime_approaches(df, idx, label=""):
    """Test different regime-conditional approaches."""
    # Build regime maps using different methods
    regime_methods = {
        "csi300_r20": lambda r: (
            "CRASH" if r < -0.05 else ("STRESS" if r < -0.03 else "NORMAL")
        ),
        "csi500_r20": lambda r: (
            "CRASH" if r < -0.05 else ("STRESS" if r < -0.03 else "NORMAL")
        ),
        "ratio_r20": lambda r: (
            "CRASH" if r < -0.03 else ("STRESS" if r < -0.015 else "NORMAL")
        ),
    }

    for method_name, get_regime in regime_methods.items():
        regime_map = {}
        for _, row in idx.iterrows():
            if method_name == "csi300_r20":
                regime_map[row["d"]] = get_regime(
                    row.get("csi300_r20", 0) if pd.notna(row.get("csi300_r20")) else 0
                )
            elif method_name == "csi500_r20":
                regime_map[row["d"]] = get_regime(
                    row.get("csi500_r20", 0) if pd.notna(row.get("csi500_r20")) else 0
                )
            else:
                regime_map[row["d"]] = get_regime(
                    row.get("ratio_r20", 0) if pd.notna(row.get("ratio_r20")) else 0
                )

        MULT = {
            "NORMAL": {"vol": +1.0, "cap": +1.0, "mom": -1.0},
            "STRESS": {"vol": +0.5, "cap": -0.5, "mom": +0.5},
            "CRASH": {"vol": +0.8, "cap": -1.0, "mom": +1.0},
        }

        # Compute regime-conditional IC
        ics = []
        reg_counts = {"NORMAL": 0, "STRESS": 0, "CRASH": 0}
        for date, grp in df.groupby("d", sort=True):
            if len(grp) < 80:
                continue
            regime = regime_map.get(date, "NORMAL")
            reg_counts[regime] += 1
            mult = MULT[regime]

            v = -cross_z(
                np.log(
                    np.maximum(grp["vol_ma20"], 1e-10)
                    / np.maximum(grp["vol_ma120"], 1e-10)
                )
            )
            c = -cross_z(np.log(np.maximum(grp["market_cap"].values, 1e-6)))
            m = cross_z(grp["ret_20d"].values)

            comp = (v * mult["vol"] + c * mult["cap"] + m * mult["mom"]) / 3.0
            r2 = grp["ret_fwd"].values
            if np.std(comp) > 1e-10:
                ic, _ = spearmanr(comp, r2)
                ics.append(ic if np.isfinite(ic) else 0.0)

        ic_a = np.mean(ics)
        ir = ic_a / np.std(ics) if np.std(ics) > 0 else 0
        print(
            f"  {method_name:>12s}: IC={ic_a:+.4f} IR={ir:+.3f} N={reg_counts['NORMAL']} S={reg_counts['STRESS']} C={reg_counts['CRASH']} ({len(ics)}d)"
        )


print("════════════════════════════════════════")
print("  5-Factor Per-Signal IC Diagnosis")
print("════════════════════════════════════════\n")

for label, s, e in [
    ("IS (2020-2025)", IS_START, IS_END),
    ("OOS (2026-H1)", OOS_START, OOS_END),
]:
    print(f"\nLoading {label}...", flush=True)
    df, idx = load_all(s, e)
    print(f"  {len(df):,} rows, {df.d.nunique()} dates", flush=True)
    per_signal_diagnosis(df, idx, label)
    print(f"\n  --- Regime approaches for {label} ---")
    test_regime_approaches(df, idx, label)
    print("\n  --- Regime counts for each method ---")
    for method in ["csi300_r20", "csi500_r20", "ratio_r20"]:
        col = {
            "csi300_r20": "csi300_r20",
            "csi500_r20": "csi500_r20",
            "ratio_r20": "ratio_r20",
        }[method]
        vals = idx[col].dropna()
        c = (vals < -0.05).sum()
        s2 = ((vals >= -0.05) & (vals < -0.03)).sum()
        n = (vals >= -0.03).sum()
        total = c + s2 + n
        print(f"    {method:>12s}: N={n} S={s2} C={c} (total {total})")

print("\nDone!")
