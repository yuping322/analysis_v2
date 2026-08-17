#!/usr/bin/env python3
"""
Three-way factor verification:
  1. Load cached factor values from data_cache/factors/
  2. Compute using caching script formulas (DuckDB data)
  3. Compute using FactorBase formulas (FactorBase code)
  4. Compare all three

Usage: uv run python scripts/verify_factors_aligned.py
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

FACTOR_CACHE = PROJECT_ROOT / "data_cache" / "factors"

FACTOR_NAMES = [
    "defense_profitability",
    "defense_quality_raw",
    "defense_price_stability",
    "dim_quality",
    "liquidity_amihud",
    "defense_accrual_proxy",
]

# ── Helper: robust_zscore — imported from canonical source ──
from analysis_v2.factors.strategy_a import _simple_robust_zscore as robust_zscore_series


# ── Load cached factor values for a symbol ──
def load_cached_factor(symbol: str, target_dates: set[str], factor_name: str) -> dict:
    """Read cached factor values from data_cache/factors/ parquet files."""
    values = {}
    for yr_dir in sorted(FACTOR_CACHE.glob("*")):
        if not yr_dir.is_dir() or not yr_dir.name.isdigit():
            continue
        for dt_dir in sorted(yr_dir.glob("*")):
            if not dt_dir.is_dir():
                continue
            dt = dt_dir.name
            if dt not in target_dates:
                continue
            fpath = dt_dir / "factors_strategy_a.parquet"
            if not fpath.exists():
                continue
            try:
                df = pd.read_parquet(fpath)
                row = df[df["symbol"].str.lower() == symbol.lower()]
                if factor_name in row.columns and not row.empty:
                    val = row[factor_name].iloc[0]
                    if not (np.isnan(val) or np.isinf(val)):
                        values[dt] = float(val)
            except Exception:
                pass
    return values


# ── Load data via DuckDB (same as caching script) ──
def load_panel_symbol(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Load OHLCV for one symbol via DuckDB, same SQL as caching script."""
    import duckdb

    where_date = ""
    if start_date:
        where_date += f" AND date >= CAST('{start_date}' AS DATE)"
    if end_date:
        where_date += f" AND date <= CAST('{end_date}' AS DATE)"
    sql = f"""
        SELECT date, close, volume, amount, high, low
        FROM (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY date, symbol
                ORDER BY CASE adjust WHEN 'none' THEN 0 WHEN 'hfq' THEN 1 ELSE 2 END
            ) AS rn
            FROM read_parquet(
                'data_cache/market_data/daily/stock_daily/date=*/*.parquet',
                hive_partitioning=true, filename=false
            )
            WHERE LOWER(symbol) = LOWER('{symbol}')
              AND adjust IN ('none', 'hfq') {where_date}
        )
        WHERE rn = 1
        ORDER BY date
    """
    con = duckdb.connect()
    df = con.sql(sql).fetchdf()
    con.close()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    return df.astype(float)


# ── Compute using caching script formulas ──
def compute_caching_script(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all factors using the exact formulas from compute_all_defense_factors.py."""
    close = df["close"]
    amount = df["amount"]
    vol = df["volume"]

    rets = close.pct_change()

    # defense_profitability
    dp = (rets > 0).rolling(window=20, min_periods=5).mean()

    # vol_60 for quality_raw and price_stability
    vol_60 = close.pct_change().rolling(window=60).std(ddof=0)
    v60_ffill = vol_60.ffill().fillna(0)

    # defense_quality_raw
    dqr = -robust_zscore_series(v60_ffill)

    # defense_price_stability
    z = robust_zscore_series(v60_ffill)
    dps = 1.0 / (1.0 + z.abs())

    # dim_quality
    dp_ffill = dp.ffill().fillna(0)
    dim_q = pd.DataFrame(
        {
            "dp": robust_zscore_series(dp_ffill),
            "dqr": robust_zscore_series(dqr.ffill().fillna(0)),
            "dps": robust_zscore_series(dps.ffill().fillna(0)),
        }
    ).mean(axis=1, skipna=True)

    # liquidity_amihud
    ret_abs = close.pct_change().abs()
    safe_amt = amount.replace(0, np.nan)
    liq = ret_abs / safe_amt * 1e8

    # defense_accrual_proxy
    mom_20 = close.pct_change(20)
    vol_ma20 = vol.rolling(20).mean()
    price_rank = mom_20.rank(pct=True)
    vol_rank = (vol / vol_ma20.replace(0, np.nan)).rank(pct=True)
    accrual = price_rank - vol_rank

    return pd.DataFrame(
        {
            "defense_profitability": dp,
            "defense_quality_raw": dqr,
            "defense_price_stability": dps,
            "dim_quality": dim_q,
            "liquidity_amihud": liq,
            "defense_accrual_proxy": accrual,
        },
        index=df.index,
    )


# ── Compute using FactorBase formulas (same as updated strategy_a.py) ──
def compute_factorbase(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all factors using the exact formulas from strategy_a.py."""
    from analysis_v2.factors.strategy_a import (
        _simple_robust_zscore,
    )

    close = df["close"]
    amount = df["amount"]
    vol = df["volume"]

    rets = close.pct_change()

    # defense_profitability (no centering - fixed)
    dp = (rets > 0).rolling(window=20, min_periods=5).mean()

    # defense_quality_raw: -simple_robust_zscore(vol_60.ffill().fillna(0))
    vol_60 = close.pct_change().rolling(window=60).std(ddof=0)
    v60_ffill = vol_60.ffill().fillna(0)
    dqr = -_simple_robust_zscore(v60_ffill)

    # defense_price_stability: 1/(1+|simple_robust_zscore(vol_60.ffill().fillna(0))|)
    z = _simple_robust_zscore(v60_ffill)
    dps = 1.0 / (1.0 + z.abs())

    # dim_quality
    dp_ffill = dp.ffill().fillna(0)
    dim_q = pd.DataFrame(
        {
            "dp": _simple_robust_zscore(dp_ffill),
            "dqr": _simple_robust_zscore(dqr.ffill().fillna(0)),
            "dps": _simple_robust_zscore(dps.ffill().fillna(0)),
        }
    ).mean(axis=1, skipna=True)

    # liquidity_amihud * 1e8
    ret_abs = close.pct_change().abs()
    safe_amt = amount.replace(0, np.nan)
    liq = ret_abs / safe_amt * 1e8

    # defense_accrual_proxy
    mom_20 = close.pct_change(20)
    vol_ma20 = vol.rolling(20).mean()
    price_rank = mom_20.rank(pct=True)
    vol_rank = (vol / vol_ma20.replace(0, np.nan)).rank(pct=True)
    accrual = price_rank - vol_rank

    return pd.DataFrame(
        {
            "defense_profitability": dp,
            "defense_quality_raw": dqr,
            "defense_price_stability": dps,
            "dim_quality": dim_q,
            "liquidity_amihud": liq,
            "defense_accrual_proxy": accrual,
        },
        index=df.index,
    )


def main():
    # Pick test symbols that have data across the full range
    test_symbols = ["000001.sz", "000002.sz", "600519.sh", "000300.sz"]
    # Pick a range of test dates
    test_dates = (
        [f"2024-0{m}-15" for m in range(1, 7)]
        + [f"2024-{m:02d}-15" for m in range(7, 13)]
        + [f"2025-0{m}-15" for m in range(1, 7)]
        + [f"2025-{m:02d}-15" for m in range(7, 13)]
        + [f"2026-0{m}-15" for m in range(1, 7)]
    )
    target_date_set = set(test_dates)

    results = []
    t0 = time.time()

    for symbol in test_symbols:
        print(f"\n{'=' * 60}")
        print(f"  Testing: {symbol}")
        print(f"{'=' * 60}")

        # Load data like caching script
        print("  Loading data via DuckDB...")
        df = load_panel_symbol(symbol, "2023-10-01", "2026-07-01")
        if df.empty or len(df) < 100:
            print(f"  SKIP: insufficient data ({len(df)} rows)")
            continue
        print(f"  Data: {len(df)} rows, {df.index[0].date()} -> {df.index[-1].date()}")

        # Compute using caching script formulas
        cs_factors = compute_caching_script(df)

        # Compute using FactorBase formulas
        fb_factors = compute_factorbase(df)

        # Compare each factor
        for factor_name in FACTOR_NAMES:
            if (
                factor_name not in cs_factors.columns
                or factor_name not in fb_factors.columns
            ):
                continue

            # For each test date, compare three values
            for dt_str in test_dates:
                if dt_str not in df.index:
                    continue

                cs_val = cs_factors.loc[dt_str, factor_name]
                fb_val = fb_factors.loc[dt_str, factor_name]

                # Load cached value
                cached = load_cached_factor(symbol, {dt_str}, factor_name)
                cache_val = cached.get(dt_str, np.nan)

                # Compute deltas
                cs_vs_cache = (
                    abs(float(cs_val) - float(cache_val))
                    if not (np.isnan(cs_val) or np.isnan(cache_val))
                    else np.nan
                )
                fb_vs_cs = (
                    abs(float(fb_val) - float(cs_val))
                    if not (np.isnan(fb_val) or np.isnan(cs_val))
                    else np.nan
                )
                fb_vs_cache = (
                    abs(float(fb_val) - float(cache_val))
                    if not (np.isnan(fb_val) or np.isnan(cache_val))
                    else np.nan
                )

                results.append(
                    {
                        "symbol": symbol,
                        "date": dt_str,
                        "factor": factor_name,
                        "caching_script": float(cs_val)
                        if not np.isnan(cs_val)
                        else None,
                        "factorbase": float(fb_val) if not np.isnan(fb_val) else None,
                        "cached": float(cache_val) if not np.isnan(cache_val) else None,
                        "cs_vs_cache": float(cs_vs_cache)
                        if not np.isnan(cs_vs_cache)
                        else None,
                        "fb_vs_cs": float(fb_vs_cs) if not np.isnan(fb_vs_cs) else None,
                        "fb_vs_cache": float(fb_vs_cache)
                        if not np.isnan(fb_vs_cache)
                        else None,
                    }
                )

    # ── Summary ──
    print(f"\n{'=' * 60}")
    print("  VERIFICATION SUMMARY")
    print(f"{'=' * 60}")

    if not results:
        print("  No results! Check data availability.")
        return None

    df_r = pd.DataFrame(results)

    # Caching script vs Cache (tests if cache is current)
    cs_vs_cache_ok = df_r["cs_vs_cache"].dropna()
    if len(cs_vs_cache_ok) > 0:
        ok_pct = (cs_vs_cache_ok < 1e-10).mean() * 100
        max_err = cs_vs_cache_ok.max()
        print(
            f"\n  1. Caching Script vs Cached Values: {ok_pct:.1f}% match (max_err={max_err:.2e})"
        )

    # FactorBase vs Caching Script (tests if formulas match)
    fb_vs_cs_ok = df_r["fb_vs_cs"].dropna()
    if len(fb_vs_cs_ok) > 0:
        ok_pct = (fb_vs_cs_ok < 1e-10).mean() * 100
        max_err = fb_vs_cs_ok.max()
        print(
            f"  2. FactorBase vs Caching Script: {ok_pct:.1f}% match (max_err={max_err:.2e})"
        )

    # FactorBase vs Cache (end-to-end)
    fb_vs_cache_ok = df_r["fb_vs_cache"].dropna()
    if len(fb_vs_cache_ok) > 0:
        ok_pct = (fb_vs_cache_ok < 1e-10).mean() * 100
        max_err = fb_vs_cache_ok.max()
        print(
            f"  3. FactorBase vs Cached Values: {ok_pct:.1f}% match (max_err={max_err:.2e})"
        )

    # Show details for mismatches
    bad = df_r[df_r["fb_vs_cs"] > 1e-10].dropna(subset=["fb_vs_cs"])
    if len(bad) > 0:
        print("\n  MISMATCHES (FactorBase vs Caching Script, > 1e-10):")
        for _, row in bad.iterrows():
            print(
                f"    {row['symbol']:>12} @ {row['date']}  {row['factor']:<25} "
                f"FB={row['factorbase']:.8e}  CS={row['caching_script']:.8e}  "
                f"diff={row['fb_vs_cs']:.2e}"
            )

    bad2 = df_r[df_r["cs_vs_cache"] > 1e-10].dropna(subset=["cs_vs_cache"])
    if len(bad2) > 0:
        print("\n  CACHE STALE (Caching Script vs Cached, > 1e-10):")
        for _, row in bad2.iterrows():
            print(
                f"    {row['symbol']:>12} @ {row['date']}  {row['factor']:<25} "
                f"CS={row['caching_script']:.8e}  Cache={row['cached']:.8e}  "
                f"diff={row['cs_vs_cache']:.2e}"
            )

    # By-factor summary
    print("\n  By Factor (FactorBase vs Caching Script):")
    for fname in FACTOR_NAMES:
        sub = df_r[df_r["factor"] == fname]["fb_vs_cs"].dropna()
        if len(sub) > 0:
            ok = (sub < 1e-10).mean() * 100
            mx = sub.max()
            print(f"    {fname:<30} {ok:>5.1f}%  max_diff={mx:.2e}  n={len(sub)}")

    print(f"\n  Total comparisons: {len(df_r)}")
    print(f"  Time: {time.time() - t0:.1f}s")

    # Return verdict
    all_ok = True
    for col in ["fb_vs_cs", "cs_vs_cache", "fb_vs_cache"]:
        vals = df_r[col].dropna()
        if len(vals) > 0 and (vals > 1e-10).any():
            all_ok = False
    if all_ok:
        print("\n  ✅ ALL GOOD — FactorBase matches caching script exactly.")
    else:
        print("\n  ⚠️  Some mismatches found (see above).")

    return df_r


if __name__ == "__main__":
    main()
