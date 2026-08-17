#!/usr/bin/env python3
"""
Verify that data_cache/factors/ cached values match independent computation.

Approach:
  1. Load ALL data (including warmup) via DuckDB — same approach as compute_all_defense_factors.py
  2. Compute each factor for each symbol's full time series
  3. Compare with cached data from data_cache/factors/

All formulas and parameters match analysis_v2/factors/strategy_a.py and
scripts/compute_all_defense_factors.py exactly.

Exits with code 0 only if all comparisons pass within tolerance.
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

FACTOR_CACHE = Path("data_cache/factors")

# Must match scripts/compute_all_defense_factors.py
WARMUP_DAYS = 130
OUTPUT_START = "2024-01-01"
OUTPUT_END = "2026-07-03"

FACTOR_NAMES = [
    "defense_profitability",
    "defense_quality_raw",
    "defense_price_stability",
    "dim_quality",
    "liquidity_amihud",
    "defense_accrual_proxy",
    "flow_net_mom_20",
]

TEST_SYMBOLS = [
    "000001.sz",
    "000002.sz",
    "000333.sz",
    "000651.sz",
    "000858.sz",
    "002415.sz",
    "002475.sz",
    "300059.sz",
    "300274.sz",
    "300750.sz",
    "600519.sh",
    "600036.sh",
    "600585.sh",
    "600690.sh",
    "600887.sh",
    "601318.sh",
    "601398.sh",
    "601899.sh",
    "603288.sh",
    "688981.sh",
    "000568.sz",
    "002594.sz",
    "002714.sz",
    "300124.sz",
    "300760.sz",
    "600276.sh",
    "600309.sh",
    "600809.sh",
    "601012.sh",
    "688111.sh",
]

ATOL = 1e-6


def _robust_zscore(s: pd.Series, cap: float = 5.0) -> pd.Series:
    """MAD-based robust z-score — matches analysis_v2/factors/strategy_a.py exactly."""
    s = s.astype(float).copy()
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    if mad == 0 or np.isnan(mad):
        return (s - med) / (s.std() + 1e-12)
    capped = s.clip(med - cap * mad, med + cap * mad) if cap > 0 else s
    return (capped - capped.mean()) / (capped.std() + 1e-12)


def load_symbol_panel(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Load OHLCV data for ONE symbol, preferring adjust='none' over 'hfq'.

    Matches compute_all_defense_factors.py SQL exactly.
    """
    import duckdb

    sym_lower = symbol.lower().strip()
    sql = f"""
        SELECT date, close, amount, volume
        FROM (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY date, symbol
                ORDER BY CASE adjust WHEN 'none' THEN 0 WHEN 'hfq' THEN 1 ELSE 2 END
            ) AS rn
            FROM read_parquet(
                'data_cache/market_data/daily/stock_daily/date=*/*.parquet',
                hive_partitioning=true, filename=false
            )
            WHERE LOWER(symbol) = '{sym_lower}'
              AND adjust IN ('none', 'hfq')
              AND date >= CAST('{start_date}' AS DATE)
              AND date <= CAST('{end_date}' AS DATE)
        )
        WHERE rn = 1
        ORDER BY date
    """
    con = duckdb.connect()
    df = con.sql(sql).fetchdf()
    con.close()
    if df.empty:
        return pd.DataFrame()
    df = df.set_index("date").sort_index()
    for c in ["close", "amount", "volume"]:
        df[c] = df[c].astype(float)
    return df


def load_money_flow_symbol(symbol: str, start_date: str, end_date: str) -> pd.Series:
    """Load net_inflow for one symbol."""
    mf_dir = Path("data_cache/market_data/daily/money_flow")
    if not mf_dir.exists():
        return pd.Series(dtype=float)
    import duckdb

    sym_lower = symbol.lower().strip()
    sql = f"""
        SELECT date, net_inflow
        FROM read_parquet(
            '{mf_dir}/date=*/*.parquet',
            hive_partitioning=true, filename=false
        )
        WHERE LOWER(symbol) = '{sym_lower}'
          AND date >= CAST('{start_date}' AS DATE)
          AND date <= CAST('{end_date}' AS DATE)
          AND net_inflow IS NOT NULL
        ORDER BY date
    """
    con = duckdb.connect()
    df = con.sql(sql).fetchdf()
    con.close()
    if df.empty:
        return pd.Series(dtype=float)
    return df.set_index("date")["net_inflow"].sort_index()


def compute_all_factors(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Compute ALL strategy_a factors for one symbol
    using the same formulas and approach as compute_all_defense_factors.py.
    """
    warmup_start = (pd.Timestamp(start_date) - pd.Timedelta(days=WARMUP_DAYS)).strftime(
        "%Y-%m-%d"
    )

    raw = load_symbol_panel(symbol, warmup_start, end_date)
    if raw.empty:
        return pd.DataFrame()
    close = raw["close"]
    amount = raw["amount"]
    volume = raw["volume"]

    # ── factors from OHLCV ──
    rets = close.pct_change()
    dp = (rets > 0).rolling(window=20, min_periods=5).mean() - 0.5

    log_ret = np.log(close / close.shift(1))
    vol_60 = close.pct_change().rolling(window=60, min_periods=20).std()
    dqr = log_ret.rolling(window=60, min_periods=20).mean() / vol_60.replace(0, np.nan)

    cv_60 = vol_60 / close.rolling(window=60).mean().replace(0, np.nan)
    dps = -cv_60

    dim_q = pd.DataFrame(
        {
            "dp": _robust_zscore(dp.ffill().fillna(0)),
            "dqr": _robust_zscore(dqr.ffill().fillna(0)),
            "dps": _robust_zscore(dps.ffill().fillna(0)),
        }
    ).mean(axis=1, skipna=True)

    ret_abs = close.pct_change().abs()
    safe_amt = amount.replace(0, np.nan)
    liq = ret_abs / safe_amt

    mom_20 = close.pct_change(20)
    vol_ma20 = volume.rolling(20).mean()
    price_rank = mom_20.rank(pct=True)
    vol_rank = (volume / vol_ma20.replace(0, np.nan)).rank(pct=True)
    accrual = price_rank - vol_rank

    # ── flow_net_mom_20 (money flow, joined with fillna(0)) ──
    mf = load_money_flow_symbol(symbol, warmup_start, end_date)
    mf_reindexed = mf.reindex(raw.index, method=None)
    inflow = mf_reindexed.fillna(0)
    flow = inflow.rolling(window=20, min_periods=5).sum()

    result = pd.DataFrame(
        {
            "defense_profitability": dp,
            "defense_quality_raw": dqr,
            "defense_price_stability": dps,
            "dim_quality": dim_q,
            "liquidity_amihud": liq,
            "defense_accrual_proxy": accrual,
            "flow_net_mom_20": flow,
        }
    )

    # ── Trim to output range ──
    output_mask = result.index >= pd.Timestamp(start_date)
    return result[output_mask]


def fetch_cached(symbol: str, date_str: str) -> dict[str, float | None]:
    """Fetch ALL factor values for a single (symbol, date) from cache."""
    year = date_str[:4]
    cache_file = FACTOR_CACHE / year / date_str / "factors_strategy_a.parquet"
    if not cache_file.exists():
        return {}
    try:
        df = pd.read_parquet(cache_file, columns=[*FACTOR_NAMES, "symbol"])
        row = df[df["symbol"] == symbol.lower()]
        if row.empty:
            return {}
        result = {}
        for fn in FACTOR_NAMES:
            val = row[fn].iloc[0]
            if val is not None and isinstance(val, (int, float)) and math.isfinite(val):
                result[fn] = float(val)
        return result
    except Exception:
        return {}


def main():
    # Use the exact same output range as compute_all_defense_factors.py
    test_dates = list(
        pd.date_range(OUTPUT_START, OUTPUT_END, freq="25D").strftime("%Y-%m-%d")
    )

    print("=" * 70)
    print(
        f"Verifying {len(FACTOR_NAMES)} factors × {len(TEST_SYMBOLS)} symbols × {len(test_dates)} dates"
    )
    print(f"Warmup: {WARMUP_DAYS}d, Range: {OUTPUT_START} ~ {OUTPUT_END}")
    print(f"Tolerance: ATOL={ATOL}")
    print("=" * 70)

    total_passed = 0
    total_failed = 0
    total_checks = 0

    for factor_name in FACTOR_NAMES:
        t0 = time.time()
        factor_passed = 0
        factor_failed = 0
        max_diff = 0.0
        examples = []

        for sym in TEST_SYMBOLS:
            # Compute full time series for this symbol (includes warmup)
            full_factors = compute_all_factors(sym, OUTPUT_START, OUTPUT_END)
            if full_factors.empty or factor_name not in full_factors.columns:
                continue

            for dt_str in test_dates:
                dt = pd.Timestamp(dt_str)
                if dt not in full_factors.index:
                    continue

                computed = full_factors.loc[dt, factor_name]
                if not (isinstance(computed, float) and math.isfinite(computed)):
                    continue

                cached = fetch_cached(sym, dt_str).get(factor_name)
                if cached is None:
                    continue

                total_checks += 1
                diff = abs(float(computed) - cached)

                if diff <= ATOL:
                    factor_passed += 1
                    max_diff = max(max_diff, diff)
                else:
                    factor_failed += 1
                    max_diff = max(max_diff, diff)
                    if len(examples) < 5:
                        examples.append((sym, dt_str, float(computed), cached, diff))

        elapsed = time.time() - t0
        status = "✅ PASS" if factor_failed == 0 else "❌ FAIL"
        print(f"\n{status}  {factor_name}")
        print(
            f"     Checks: {factor_passed} passed / {factor_failed} failed / {factor_passed + factor_failed} total"
        )
        print(f"     Max abs diff: {max_diff:.2e}")
        print(f"     Time: {elapsed:.1f}s")

        for sym, dt_str, comp, cach, diff in examples:
            print(
                f"     ❌ {sym} @ {dt_str}: computed={comp:.6f} vs cached={cach:.6f} (Δ={diff:.2e})"
            )

        total_passed += factor_passed
        total_failed += factor_failed

    print("\n" + "=" * 70)
    print(
        f"Total: {total_checks} comparisons: {total_passed} passed, {total_failed} failed"
    )
    if total_failed == 0:
        print("✅ ALL FACTORS VERIFIED — cached values match independent computation")
    else:
        print(f"❌ {total_failed} MISMATCHES found!")
        sys.exit(1)


if __name__ == "__main__":
    main()
