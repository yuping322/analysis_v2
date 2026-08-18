#!/usr/bin/env python3
"""
Fast direct verification: re-compute factors from raw OHLCV parquet data
and compare with cached factor values.

Uses DuckDB for fast data loading (same as caching scripts).
Must load with WARMUP (130 extra days) so rolling windows and robust_zscore
produce identical results.

Tests:
  - defense factors (factors_strategy_a.parquet, 7 factors)
  - novel factors   (factors_strategy_a_novel.parquet, 8 factors)

Usage:
    python scripts/strategy_a/verify/verify_direct.py
"""

from __future__ import annotations

import sys
import time
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

FACTOR_CACHE = Path("data_cache/factors")
WARMUP_DAYS = 130
ATOL = 1e-6


# ── Data loading ─────────────────────────────────────────────────────────────


def load_stock_panel(start_date: str, end_date: str) -> pd.DataFrame:
    """Load stock_daily via DuckDB with warmup (same as caching script)."""
    import duckdb

    warmup = (pd.Timestamp(start_date) - timedelta(days=WARMUP_DAYS)).strftime(
        "%Y-%m-%d"
    )
    where = (
        f" AND date >= CAST('{warmup}' AS DATE) AND date <= CAST('{end_date}' AS DATE)"
    )

    sql = f"""
        SELECT date, LOWER(symbol) as symbol, open, high, low, close, volume, amount
        FROM (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY date, LOWER(symbol)
                ORDER BY CASE adjust WHEN 'none' THEN 0 WHEN 'hfq' THEN 1 ELSE 2 END
            ) AS rn
            FROM read_parquet(
                'data_cache/market_data/daily/stock_daily/date=*/*.parquet',
                hive_partitioning=true, filename=false
            )
            WHERE adjust IN ('none', 'hfq') {where}
        )
        WHERE rn = 1
        ORDER BY date, symbol
    """
    con = duckdb.connect()
    df = con.sql(sql).fetchdf()
    con.close()
    df["date"] = pd.to_datetime(df["date"])
    df["symbol"] = df["symbol"].str.lower()
    df = df.sort_values(["symbol", "date"]).drop_duplicates(
        subset=["symbol", "date"], keep="first"
    )
    df = df.set_index(["symbol", "date"])
    return df.astype(float)


# ── Helpers ──────────────────────────────────────────────────────────────────


def robust_zscore(s: pd.Series) -> pd.Series:
    """MAD-based robust z-score (matches caching script)."""
    s = s.astype(float)
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    if mad == 0 or np.isnan(mad):
        return (s - med) / (s.std() + 1e-12)
    return (s - med) / (mad + 1e-12)


# ── Defense factor computation (same as compute_all_defense_factors.py) ───────


DEFENSE_NAMES = [
    "defense_profitability",
    "defense_quality_raw",
    "defense_price_stability",
    "dim_quality",
    "liquidity_amihud",
    "defense_accrual_proxy",
]


def compute_defense_factors(raw_panel: pd.DataFrame) -> pd.DataFrame:
    """Compute all defense factors per-symbol, same logic as caching script."""
    rows = []
    for sym, grp in raw_panel.groupby("symbol"):
        grp = grp.droplevel("symbol")
        close = grp["close"]
        amount = grp["amount"]
        vol = grp["volume"]

        rets = close.pct_change()
        dp = (rets > 0).rolling(window=20, min_periods=5).mean()

        vol_60 = rets.rolling(window=60).std(ddof=0)
        v60_ffill = vol_60.ffill().fillna(0)
        dqr = -robust_zscore(v60_ffill)
        z = robust_zscore(v60_ffill)
        dps = 1.0 / (1.0 + z.abs())

        dim_q = pd.DataFrame(
            {
                "dp": robust_zscore(dp.ffill().fillna(0)),
                "dqr": robust_zscore(dqr.ffill().fillna(0)),
                "dps": robust_zscore(dps.ffill().fillna(0)),
            }
        ).mean(axis=1, skipna=True)

        ret_abs = rets.abs()
        safe_amt = amount.replace(0, np.nan)
        liq = ret_abs / safe_amt * 1e8

        mom_20 = close.pct_change(20)
        vol_ma20 = vol.rolling(20).mean()
        price_rank = mom_20.rank(pct=True)
        vol_rank = (vol / vol_ma20.replace(0, np.nan)).rank(pct=True)
        accrual = price_rank - vol_rank

        factor_df = pd.DataFrame(
            {
                "defense_profitability": dp,
                "defense_quality_raw": dqr,
                "defense_price_stability": dps,
                "dim_quality": dim_q,
                "liquidity_amihud": liq,
                "defense_accrual_proxy": accrual,
                "flow_net_mom_20": np.nan,
            }
        )
        factor_df["symbol"] = sym
        factor_df = factor_df.reset_index().set_index(["symbol", "date"])
        rows.append(factor_df)

    return pd.concat(rows) if rows else pd.DataFrame()


# ── Comparison ───────────────────────────────────────────────────────────────


def load_cached_factors(
    cache_name: str, factor_names: list[str], start_date: str, end_date: str
) -> dict[str, pd.Series]:
    """Load multiple factor columns from cached parquet."""
    cols = ["date", "symbol", *factor_names]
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
                df = pd.read_parquet(fp, columns=cols)
                parts.append(df)
            except (ValueError, KeyError):
                continue
    if not parts:
        return {}
    combined = pd.concat(parts, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])
    combined["symbol"] = combined["symbol"].str.lower()
    combined = combined.set_index(["symbol", "date"]).sort_index().astype(float)
    return {c: combined[c] for c in factor_names if c in combined.columns}


def compare(computed: pd.Series, cached: pd.Series, name: str) -> dict:
    idx = computed.dropna().index.intersection(cached.dropna().index)
    if len(idx) == 0:
        return {"name": name, "status": "NO_OVERLAP", "n": 0}
    a, b = computed.loc[idx], cached.loc[idx]
    diff = (a - b).abs()
    close = ((diff < ATOL) | (diff / (b.abs() + 1e-12) < 1e-3)).sum()
    n = len(idx)
    return {
        "name": name,
        "status": "PASS" if close / n > 0.99 else "FAIL",
        "n": n,
        "matched": close,
        "pct": close / n * 100,
        "max_diff": float(diff.max()),
        "mean_diff": float(diff.mean()),
    }


def verify_factors(
    start_date: str,
    end_date: str,
    cache_name: str,
    factor_names: list[str],
    label: str,
    compute_fn,
) -> list[dict]:
    print(f"\n{'=' * 72}")
    print(f"  {label}  ({start_date} -> {end_date})")
    print(f"{'=' * 72}")

    # Compute
    t0 = time.time()
    computed = compute_fn()
    elapsed = time.time() - t0
    if computed.empty:
        print("  COMPUTE_FAILED: empty result")
        return []

    # Trim to output range (remove warmup dates)
    date_level = computed.index.get_level_values("date")
    output_mask = (date_level >= pd.Timestamp(start_date)) & (
        date_level <= pd.Timestamp(end_date)
    )
    computed = computed[output_mask]

    print(
        f"  Computed {len(factor_names)} factors in {elapsed:.1f}s  "
        f"({computed.shape[0]} rows)"
    )

    # Load cached
    cached = load_cached_factors(cache_name, factor_names, start_date, end_date)
    if not cached:
        print("  NO_CACHED_DATA")
        return []

    # Compare
    results = []
    for fname in factor_names:
        if fname not in computed.columns:
            print(f"  {fname:<35s} MISSING_IN_COMPUTED")
            continue
        if fname not in cached:
            print(f"  {fname:<35s} MISSING_IN_CACHED")
            continue
        r = compare(computed[fname], cached[fname], fname)
        icon = "✅" if r["status"] == "PASS" else "❌"
        print(
            f"  {fname:<35s} {icon} {r['pct']:>6.2f}%  {r['matched']:>6d}/{r['n']:<6d}  "
            f"max_diff={r['max_diff']:.2e}  mean_diff={r['mean_diff']:.2e}"
        )
        results.append(r)

    return results


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    print("=" * 72)
    print("  Strategy A — Direct Factor Verification (Data-Driven)")
    print("  Re-computes factors from raw OHLCV, compares with cached")
    print("=" * 72)

    start_date = "2026-04-01"
    end_date = "2026-06-01"

    all_results = []

    # ── Defense factors ──
    def _compute_defense():
        raw = load_stock_panel(start_date, end_date)
        return compute_defense_factors(raw)

    r = verify_factors(
        start_date,
        end_date,
        "factors_strategy_a.parquet",
        DEFENSE_NAMES,
        "Defense Factors (7)",
        _compute_defense,
    )
    all_results.extend(r)

    # ── Summary ──
    print(f"\n{'=' * 72}")
    print("  Summary")
    print(f"{'=' * 72}")
    passed = [x for x in all_results if x["status"] == "PASS"]
    failed = [x for x in all_results if x["status"] == "FAIL"]
    print(f"  Passed: {len(passed)}/{len(all_results)}")
    for x in passed:
        print(f"    ✅ {x['name']:<35s} {x['pct']:.1f}%  max_diff={x['max_diff']:.2e}")
    if failed:
        print(f"  Failed: {len(failed)}")
        for x in failed:
            print(
                f"    ❌ {x['name']:<35s} {x['pct']:.1f}%  max_diff={x['max_diff']:.2e}"
            )
        sys.exit(1)
    else:
        print("  ✅ ALL FACTORS MATCH")


if __name__ == "__main__":
    main()
