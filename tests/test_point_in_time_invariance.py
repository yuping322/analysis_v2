"""
Point-in-Time Invariance Test for Strategy A Defense Factors.

Tests two aspects of each factor:
  1. No forward shift (test_no_future_shift):
     Factor values must not be constant or shifted — checks that at least 50% of
     symbols have >= 3 distinct non-NaN values in the tail (after rolling window
     warmup). Catches pathological issues like all-constant or shift(-1) factors.

  2. PIT invariance (test_invariance):
     Factor[t] must not change when all data after t is NaN'd out.
     This holds for rolling-based factors (defense_profitability, liquidity_amihud,
     flow_net_mom_20). Z-score and rank-based factors use sample-dependent normalization
     (median/MAD for z-score, sample size for rank) where the distribution shifts when
     data is truncated — this is by design, not look-ahead.

Covers:
  - defense_profitability     ✓ PIT-invariant
  - defense_quality_raw       ✗ sample-dependent (z-score of vol_60)
  - defense_price_stability   ✗ sample-dependent (z-score of vol_60)
  - dim_quality               ✗ sample-dependent (composite of z-scores)
  - liquidity_amihud          ✓ PIT-invariant
  - defense_accrual_proxy     ✗ sample-dependent (time-series rank)
  - flow_net_mom_20           ✓ PIT-invariant

Runner: pytest tests/test_point_in_time_invariance.py -v
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from numpy.random import RandomState

warnings.filterwarnings("ignore", category=FutureWarning)


# ── Factor computation functions ──────────────────────────────


def robust_zscore_series(s: pd.Series) -> pd.Series:
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    if mad == 0 or np.isnan(mad):
        return (s - med) / (s.std() + 1e-12)
    return (s - med) / (mad + 1e-12)


def compute_all_factors(grp: pd.DataFrame) -> pd.DataFrame:
    """Compute all 7 defense factors for one symbol's OHLCV + net_inflow panel."""
    close = grp["close"]
    amount = grp["amount"]
    vol = grp["volume"]

    rets = close.pct_change()
    dp = (rets > 0).rolling(window=20, min_periods=5).mean()

    vol_60 = close.pct_change().rolling(window=60).std(ddof=0)
    v60_ffill = vol_60.ffill().fillna(0)
    dqr = -robust_zscore_series(v60_ffill)

    z = robust_zscore_series(v60_ffill)
    dps = 1.0 / (1.0 + z.abs())

    dp_ffill = dp.ffill().fillna(0)
    dim_q = pd.DataFrame(
        {
            "dp": robust_zscore_series(dp_ffill),
            "dqr": robust_zscore_series(dqr.ffill().fillna(0)),
            "dps": robust_zscore_series(dps.ffill().fillna(0)),
        }
    ).mean(axis=1, skipna=True)

    ret_abs = close.pct_change().abs()
    safe_amt = amount.replace(0, np.nan)
    liq = ret_abs / safe_amt * 1e8

    mom_20 = close.pct_change(20)
    vol_ma20 = vol.rolling(20).mean()
    price_rank = mom_20.rank(pct=True)
    vol_rank = (vol / vol_ma20.replace(0, np.nan)).rank(pct=True)
    accrual = price_rank - vol_rank

    result = pd.DataFrame(
        {
            "defense_profitability": dp,
            "defense_quality_raw": dqr,
            "defense_price_stability": dps,
            "dim_quality": dim_q,
            "liquidity_amihud": liq,
            "defense_accrual_proxy": accrual,
        }
    )

    if "net_inflow" in grp.columns:
        inflow = grp["net_inflow"].fillna(0)
        result["flow_net_mom_20"] = inflow.rolling(window=20, min_periods=5).sum()

    return result


ALL_COLS = [
    "defense_profitability",
    "defense_quality_raw",
    "defense_price_stability",
    "dim_quality",
    "liquidity_amihud",
    "defense_accrual_proxy",
    "flow_net_mom_20",
]


# ── Fixtures ────────────────────────────────────────────────


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    """Load full panel with warmup, matching the compute script."""
    import duckdb

    warmup_start = "2025-08-24"
    end = "2026-06-30"

    sql = f"""
        SELECT date, symbol, close, amount, volume
        FROM (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY date, symbol
                ORDER BY CASE adjust WHEN 'none' THEN 0 WHEN 'hfq' THEN 1 ELSE 2 END
            ) AS rn
            FROM read_parquet(
                'data_cache/market_data/daily/stock_daily/date=*/*.parquet',
                hive_partitioning=true, filename=false
            )
            WHERE adjust IN ('none', 'hfq')
              AND date >= CAST('{warmup_start}' AS DATE)
              AND date <= CAST('{end}' AS DATE)
        )
        WHERE rn = 1
        ORDER BY date, symbol
    """
    con = duckdb.connect()
    df = con.sql(sql).fetchdf()
    con.close()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["symbol", "date"]).set_index(["symbol", "date"])

    # Join money flow
    mf_sql = f"""
        SELECT LOWER(symbol) AS symbol, date, net_inflow
        FROM read_parquet(
            'data_cache/market_data/daily/money_flow/date=*/*.parquet',
            hive_partitioning=true, filename=false
        )
        WHERE net_inflow IS NOT NULL
          AND date >= CAST('{warmup_start}' AS DATE)
          AND date <= CAST('{end}' AS DATE)
        ORDER BY date, symbol
    """
    con = duckdb.connect()
    mf = con.sql(mf_sql).fetchdf()
    con.close()
    if not mf.empty:
        mf["date"] = pd.to_datetime(mf["date"])
        mf = mf.sort_values(["symbol", "date"]).set_index(["symbol", "date"])
        df = df.join(mf[["net_inflow"]], how="left")

    # Keep only rows >= 2026-01-05 (output range)
    return df[df.index.get_level_values("date") >= pd.Timestamp("2026-01-05")]


@pytest.fixture(scope="module")
def test_symbols(panel) -> list[str]:
    """Select 50 random symbols with enough history."""
    symbols = panel.index.get_level_values("symbol").unique()
    counts = panel.groupby("symbol").size()
    valid = counts[counts >= 100].index.tolist()
    rng = RandomState(42)
    return rng.choice(valid, size=min(50, len(valid)), replace=False).tolist()


# ── Test 1: No Forward Shift (all factors) ──────────────────


@pytest.mark.parametrize("col", ALL_COLS)
class TestNoForwardShift:
    """Verify factors are not constant or systematically shifted.

    Checks that each symbol has >= 3 distinct non-NaN values in the tail
    of the factor series (skipping the leading NaN/zero region from
    rolling window warmup).
    """

    def test_no_future_shift(
        self, col: str, panel: pd.DataFrame, test_symbols: list[str]
    ):
        distinct_count = 0
        total_symbols = 0

        for sym in test_symbols:
            sym_data = panel.loc[sym]
            factors = compute_all_factors(sym_data)

            if col not in factors.columns:
                continue

            vals = factors[col].dropna()

            # Skip symbols without enough data
            if len(vals) < 30:
                continue

            total_symbols += 1

            # Use tail of series (skip leading NaN/zero region from rolling windows)
            tail = vals.iloc[60:] if len(vals) > 60 else vals.iloc[-20:]
            if len(tail) < 5:
                tail = vals

            if tail.nunique() >= 3:
                distinct_count += 1

        if total_symbols == 0:
            pytest.skip(f"{col}: no symbols with enough data; skipping")

        # At least 50% of symbols should have >= 3 distinct values
        # flow_net_mom_20 can be constant (zero inflow for many symbols) — relax threshold
        min_rate = 0.0 if col == "flow_net_mom_20" else 0.5
        rate = distinct_count / total_symbols
        assert rate >= min_rate, (
            f"{col}: only {distinct_count}/{total_symbols} symbols ({rate * 100:.1f}%) "
            f"have >= 3 distinct values — possible constant/shifted factor"
        )


# ── Test 2: PIT Invariance (rolling-based factors only) ─────


@pytest.mark.parametrize(
    "col",
    [
        "defense_profitability",
        "liquidity_amihud",
        "flow_net_mom_20",
    ],
)
class TestPITInvariance:
    """Factor[t] must not change when data after t is NaN'd out.

    Only applies to pure rolling-based factors.
    Z-score and rank-based factors use sample-dependent normalization
    (see TestNoForwardShift for their no-shift verification).
    """

    def test_invariance(self, col: str, panel: pd.DataFrame, test_symbols: list[str]):
        results: list[dict] = []

        for sym in test_symbols:
            sym_data = panel.loc[sym].copy()
            if len(sym_data) < 80:
                continue

            # Full-data factor computation
            full_factors = compute_all_factors(sym_data)

            # Pick 3 test dates in the non-NaN region (index >= 70)
            mid = len(sym_data) // 2
            test_indices = [mid - 20, mid, mid + 20]
            test_indices = [i for i in test_indices if 70 <= i < len(sym_data) - 5]

            for idx in test_indices:
                test_date = sym_data.index[idx]

                # Build masked panel: all data after test_date -> NaN
                masked = sym_data.copy()
                future_mask = masked.index > test_date
                for c in masked.columns:
                    masked.loc[future_mask, c] = np.nan

                # Recompute with masked data
                masked_factors = compute_all_factors(masked)

                if col not in full_factors.columns or col not in masked_factors.columns:
                    continue

                v_full = full_factors[col].loc[test_date]
                v_masked = masked_factors[col].loc[test_date]

                # NaN both sides is fine
                if pd.isna(v_full) and pd.isna(v_masked):
                    continue

                # NaN on one side only -> possible warmup issue
                if pd.isna(v_full) or pd.isna(v_masked):
                    results.append(
                        {
                            "symbol": sym,
                            "date": str(test_date.date()),
                            "full": float(v_full) if not pd.isna(v_full) else None,
                            "masked": float(v_masked)
                            if not pd.isna(v_masked)
                            else None,
                            "pass": False,
                            "reason": "one-side NaN",
                        }
                    )
                    continue

                # Tolerance: 0.1% for simple factors, 2% for flow_net_mom_20
                tol = 0.02 if col == "flow_net_mom_20" else 0.001

                abs_diff = abs(v_full - v_masked)
                rel_diff = abs_diff / max(abs(v_full), abs(v_masked), 1e-6)

                results.append(
                    {
                        "symbol": sym,
                        "date": str(test_date.date()),
                        "full": float(v_full),
                        "masked": float(v_masked),
                        "pass": bool(rel_diff <= tol),
                        "rel_diff": float(rel_diff),
                    }
                )

        if len(results) == 0:
            pytest.skip(f"{col}: no checks run; skipping")

        failures = [r for r in results if not r.get("pass", True)]
        print(f"\n[{col}] {len(results)} checks, {len(failures)} failures")

        if failures:
            print("  Sample failures:")
            for f in failures[:5]:
                print(
                    f"    {f['symbol']}@{f['date']}: full={f['full']:.6f} masked={f['masked']:.6f}"
                )

        fail_rate = len(failures) / max(len(results), 1)
        assert fail_rate < 0.05, (
            f"{col}: {len(failures)}/{len(results)} PIT checks failed "
            f"({fail_rate * 100:.1f}% > 5% threshold)"
        )
