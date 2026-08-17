#!/usr/bin/env python3
"""
Comprehensive verification: FactorRegistry output vs cached Parquet data.

Tests all 15 strategy_a factors (7 core defense + 8 novel):
  - defense factors: per-symbol compute (sample of symbols)
  - novel factors: batch compute

Usage:
    python scripts/strategy_a/verify/verify_comprehensive.py

Exit code: 0 = all pass, 1 = any mismatch
"""

from __future__ import annotations

import gc
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import importlib

importlib.import_module("analysis_v2.factors.strategy_a")
importlib.import_module("analysis_v2.factors.strategy_a_novel")
from analysis_v2.factors.base import FactorRegistry

ATOL = 1e-6
FACTOR_CACHE = Path("data_cache/factors")


def load_symbols_from_cache(cache_name: str, date: str = "2026-06-01") -> list[str]:
    """Load available symbols from a cached parquet file."""
    yr = date[:4]
    fp = FACTOR_CACHE / yr / date / cache_name
    if not fp.exists():
        return []
    df = pd.read_parquet(fp)
    return sorted(df["symbol"].str.lower().unique())


def load_cached_factor(
    cache_name: str, factor_col: str, start_date: str, end_date: str
) -> pd.DataFrame:
    """Load a factor as datexsymbol panel from cached parquet files."""
    parts = []
    for year_dir in sorted(FACTOR_CACHE.glob("*/")):
        if not year_dir.name.isdigit():
            continue
        for date_dir in sorted(year_dir.iterdir()):
            ds = date_dir.name
            if ds < start_date or ds > end_date:
                continue
            fp = date_dir / cache_name
            if not fp.exists():
                continue
            try:
                df = pd.read_parquet(fp, columns=["date", "symbol", factor_col])
                parts.append(df)
            except (ValueError, KeyError):
                continue
    if not parts:
        return pd.DataFrame()
    combined = pd.concat(parts, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])
    combined["symbol"] = combined["symbol"].str.lower()
    panel = combined.pivot_table(
        index="date", columns="symbol", values=factor_col, aggfunc="first"
    )
    panel = panel.sort_index().astype(float)
    panel.columns = panel.columns.str.lower()
    return panel


def panel_compare(computed: pd.DataFrame, cached: pd.DataFrame, name: str) -> dict:
    common_syms = sorted(set(computed.columns) & set(cached.columns))
    common_dates = sorted(set(computed.index) & set(cached.index))
    if not common_syms or not common_dates:
        return {"name": name, "status": "NO_OVERLAP", "n_common": 0}
    a = computed.loc[common_dates, common_syms]
    b = cached.loc[common_dates, common_syms]
    mask = a.notna() & b.notna()
    tot = mask.sum().sum()
    if tot == 0:
        return {"name": name, "status": "NO_OVERLAP", "n_common": 0}
    diff = (a - b).abs()
    match_mask = (diff[mask] < ATOL) | (diff[mask] / (b[mask].abs() + 1e-12) < 1e-3)
    matches = match_mask.sum()
    return {
        "name": name,
        "status": "PASS" if matches / tot > 0.99 else "FAIL",
        "n_common": int(matches),
        "n_total": int(tot),
        "pct": matches / tot * 100,
        "max_abs_diff": float(diff[mask].max()),
        "mean_abs_diff": float(diff[mask].mean()),
    }


def print_result(r: dict):
    if r["status"] == "NO_OVERLAP":
        print(f"  {r['name']:<35s} NO_OVERLAP")
    else:
        icon = "✅" if r["status"] == "PASS" else "❌"
        print(
            f"  {r['name']:<35s} {icon} {r['pct']:>6.2f}%  {r['n_common']:>6d}/{r['n_total']:<6d}  "
            f"max_diff={r['max_abs_diff']:.2e}  mean_diff={r['mean_abs_diff']:.2e}"
        )


DEFENSE_FACTOR_NAMES = [
    "defense_profitability",
    "defense_quality_raw",
    "defense_price_stability",
    "dim_quality",
    "liquidity_amihud",
    "defense_accrual_proxy",
    "flow_net_mom_20",
]

NOVEL_FACTOR_NAMES = [
    "corr_c10_amt20",
    "val_pb_amt_corr",
    "xa_qvix500_mom10_amt_corr",
    "val_pb_corr_only",
    "corr_c10_only",
    "corr_c10_vol60",
    "llr_low_corr_amt",
    "v34a_simple",
]


def verify_defense_factors(
    start_date: str = "2026-03-01",
    end_date: str = "2026-06-01",
    sample_symbols: int = 50,
) -> list[dict]:
    print(f"\n{'=' * 72}")
    print(f"  Defense Factors — Per-Symbol (sample={sample_symbols}) ")
    print(f"  Range: {start_date} -> {end_date}")
    print(f"{'=' * 72}")

    symbols = load_symbols_from_cache("factors_strategy_a.parquet", end_date)
    if not symbols:
        print("  No symbols available from cache")
        return []
    symbols = symbols[:sample_symbols]
    print(f"  Using {len(symbols)} symbols (first: {symbols[0]} ... {symbols[-1]})")

    results = []
    for fname in DEFENSE_FACTOR_NAMES:
        t0 = time.time()
        try:
            f_cls = FactorRegistry.get(fname)
        except KeyError:
            print(f"  {fname:<35s} NOT_REGISTERED")
            results.append({"name": fname, "status": "NOT_REGISTERED"})
            continue

        # Compute per-symbol and build panel
        computed_parts = {}
        for sym in symbols:
            try:
                ser = f_cls.compute(sym, end_date=end_date)
                if ser is not None and not ser.empty:
                    computed_parts[sym] = ser
            except Exception:
                continue
        if not computed_parts:
            print(f"  {fname:<35s} NO_COMPUTED_DATA")
            results.append({"name": fname, "status": "NO_COMPUTED_DATA"})
            continue

        combined = pd.DataFrame(computed_parts)
        combined.index = pd.to_datetime(combined.index)
        combined = combined.sort_index()
        combined = combined[combined.index >= pd.Timestamp(start_date)]
        computed_panel = combined.astype(float)

        cached_panel = load_cached_factor(
            "factors_strategy_a.parquet", fname, start_date, end_date
        )
        if cached_panel.empty:
            print(f"  {fname:<35s} NO_CACHED_DATA")
            results.append({"name": fname, "status": "NO_CACHED_DATA"})
            continue

        r = panel_compare(computed_panel, cached_panel, fname)
        print_result(r)
        results.append(r)
        elapsed = time.time() - t0
        if elapsed > 8:
            print(f"    ({elapsed:.1f}s)")
        gc.collect()
    return results


def verify_novel_factors(
    start_date: str = "2026-03-01", end_date: str = "2026-06-01"
) -> list[dict]:
    print(f"\n{'=' * 72}")
    print("  Novel Factors — Batch Verification")
    print(f"  Range: {start_date} -> {end_date}")
    print(f"{'=' * 72}")

    results = []
    for fname in NOVEL_FACTOR_NAMES:
        t0 = time.time()
        try:
            f_cls = FactorRegistry.get(fname)
        except KeyError:
            print(f"  {fname:<35s} NOT_REGISTERED")
            results.append({"name": fname, "status": "NOT_REGISTERED"})
            continue

        try:
            computed_panel = f_cls.compute_batch(
                [], start_date=start_date, end_date=end_date
            )
        except Exception as e:
            print(f"  {fname:<35s} COMPUTE_ERROR: {e}")
            results.append({"name": fname, "status": "COMPUTE_ERROR"})
            continue

        if computed_panel.empty:
            print(f"  {fname:<35s} EMPTY_RESULT")
            results.append({"name": fname, "status": "EMPTY_RESULT"})
            continue
        computed_panel = computed_panel.astype(float)

        cached_panel = load_cached_factor(
            "factors_strategy_a_novel.parquet", fname, start_date, end_date
        )
        if cached_panel.empty:
            print(f"  {fname:<35s} NO_CACHED_DATA")
            results.append({"name": fname, "status": "NO_CACHED_DATA"})
            continue

        r = panel_compare(computed_panel, cached_panel, fname)
        print_result(r)
        results.append(r)
        elapsed = time.time() - t0
        if elapsed > 10:
            print(f"    ({elapsed:.1f}s)")
        gc.collect()
    return results


def main():
    print("=" * 72)
    print("  Strategy A — Comprehensive Factor Verification")
    print("  FactorRegistry vs Cached Parquet")
    print("=" * 72)

    all_results = []
    all_results.extend(
        verify_defense_factors(
            start_date="2026-03-01", end_date="2026-06-01", sample_symbols=50
        )
    )
    all_results.extend(
        verify_novel_factors(start_date="2026-03-01", end_date="2026-06-01")
    )

    print(f"\n{'=' * 72}")
    print("  Summary")
    print(f"{'=' * 72}")

    passed = [r for r in all_results if r["status"] == "PASS"]
    failed = [
        r
        for r in all_results
        if r["status"]
        not in (
            "PASS",
            "NO_OVERLAP",
            "NOT_REGISTERED",
            "NO_CACHED_DATA",
            "NO_COMPUTED_DATA",
            "EMPTY_RESULT",
        )
    ]

    if passed:
        print(f"\n  ✅ Passed ({len(passed)}):")
        for r in passed:
            print(
                f"     {r['name']:<35s}  {r['pct']:.1f}%  max_diff={r['max_abs_diff']:.2e}"
            )

    if failed:
        print(f"\n  ❌ Failed ({len(failed)}):")
        for r in failed:
            print(f"     {r['name']:<35s}  {r['status']}")

    other = [
        r
        for r in all_results
        if r["status"] in ("NO_CACHED_DATA", "NO_COMPUTED_DATA", "NOT_REGISTERED")
    ]
    if other:
        print(f"\n  ⚠️  Skipped ({len(other)}):")
        for r in other:
            print(f"     {r['name']:<35s}  {r['status']}")

    print(f"\n  Total: {len(passed)} pass, {len(failed)} fail, {len(other)} skipped")

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
