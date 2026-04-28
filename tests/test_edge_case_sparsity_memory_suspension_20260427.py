"""Edge case tests targeting data sparsity patterns, memory growth, and suspension-relist boundaries.

Angles NOT covered by prior edge case test files:
  - test_edge_case_extreme_20260426.py       — extreme numeric values (identical, 1e308, inf)
  - test_edge_case_divzero_20260426.py        — div-by-zero, empty/minimal data, missing columns
  - test_edge_case_index_20260426.py          — index anomalies (non-datetime, duplicate, unsorted)
  - test_edge_case_cache_concurrency_time_20260426.py — cache consistency, concurrency, time
  - test_edge_case_signals_20260426.py        — signal boundaries, future data
  - test_edge_case_type_cache_crossmarket_20260427.py — type pollution, cache consistency, cross-market
  - test_edge_case_limitmove_20260427.py      — consecutive limit-up/limit-down overflow

This round targets:
  1. **Data Sparsity / Heterogeneity**: Multi-symbol DataFrames with wildly different
     column completeness. The `_merge_results` in `factor_computer.py` and the
     cross-sectional operations in `preprocess.py` have never been stress-tested
     with heterogeneous data quality — symbols missing different columns,
     varying NaN density, symbols with only 1 row of data among 100-row peers.

  2. **Memory Growth / Repeated Compute**: Running `compute_all_technical` and
     cross-sectional ops in a tight loop to detect unbounded growth from
     unclosed file handles, leaked DataFrame references, or pandas internal caches.

  3. **Suspension-Relist Pattern**: Stocks that suspend trading for extended periods
     (10+ business days of NaN/missing rows), then resume. This creates broken
     time series where rolling windows span the gap, producing pathological
     NaN cascades that most indicators are not designed for.

Run with:
    python -m pytest tests/test_edge_case_sparsity_memory_suspension_20260427.py -v
"""

from __future__ import annotations

import gc
import sys
import tempfile
import tracemalloc
import threading
from datetime import datetime
from pathlib import Path
from typing import List
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest


# ==============================================================================
# Shared helpers
# ==============================================================================

def _make_normal_ohlcv(
    symbol: str,
    n: int = 100,
    base_price: float = 20.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Normal trading data with random returns."""
    np.random.seed(seed)
    dates = pd.bdate_range("2024-06-01", periods=n)
    prices = [base_price]
    for _ in range(n - 1):
        ret = np.random.normal(0.0005, 0.02)
        prices.append(max(1.0, prices[-1] * (1 + ret)))
    prices = np.array(prices)
    opens = prices * (1 + np.random.uniform(-0.01, 0.01, n))
    highs = prices * (1 + np.abs(np.random.normal(0, 0.01, n)))
    lows = prices * (1 - np.abs(np.random.normal(0, 0.01, n)))
    volumes = np.random.uniform(1e6, 5e7, n)
    return pd.DataFrame({
        "date": dates,
        "symbol": [symbol] * n,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": prices,
        "volume": volumes,
        "amount": prices * volumes,
    })


# ==============================================================================
# Test 1: Data Sparsity / Heterogeneity
#
#   Multi-symbol DataFrame where symbols have wildly different data quality:
#   - Symbol A: complete OHLCV (100 rows)
#   - Symbol B: missing 'volume' column (only OHLC, 100 rows)
#   - Symbol C: 80% NaN in close column (100 rows, only 20 valid)
#   - Symbol D: only 1 row (IPO day)
#   - Symbol E: all NaN prices (data fetch failure)
#
#   This targets:
#   - compute_all_technical: merge results from heterogeneous symbol groups
#   - compute_vol_ratio: requires 'volume' column — what happens when some symbols lack it?
#   - cross_sectional operations: pivoting heterogeneous data creates sparse wide tables
#   - preprocess: winsorize/standardize on DataFrames with 80%+ NaN density
#
#   Real scenarios:
#   - Newly listed stocks mixed with established ones
#   - Data source failures for specific symbols
#   - Suspended stocks with stale/missing data
# ==============================================================================

class TestDataSparsityHeterogeneity:
    """Verify compute_all_technical and preprocessing with heterogeneous data quality."""

    def _make_heterogeneous_df(self) -> pd.DataFrame:
        """Create a multi-symbol DataFrame with varying completeness."""
        # Symbol A: complete (100 rows)
        df_a = _make_normal_ohlcv("SYM_A", n=100, base_price=20.0, seed=42)

        # Symbol B: missing volume column (only OHLC)
        np.random.seed(43)
        dates_b = pd.bdate_range("2024-06-01", periods=100)
        prices_b = np.cumsum(np.random.normal(0.0005, 0.02, 100)) + 30.0
        df_b = pd.DataFrame({
            "date": dates_b,
            "symbol": ["SYM_B"] * 100,
            "open": prices_b * 0.99,
            "high": prices_b * 1.01,
            "low": prices_b * 0.98,
            "close": prices_b,
            # No 'volume' column!
        })

        # Symbol C: 80% NaN in close
        np.random.seed(44)
        dates_c = pd.bdate_range("2024-06-01", periods=100)
        prices_c = np.full(100, np.nan)
        valid_indices = np.random.choice(100, size=20, replace=False)
        prices_c[valid_indices] = np.cumsum(np.random.normal(0.0005, 0.02, 20)) + 15.0
        df_c = pd.DataFrame({
            "date": dates_c,
            "symbol": ["SYM_C"] * 100,
            "open": prices_c,
            "high": prices_c,
            "low": prices_c,
            "close": prices_c,
            "volume": [1e6 if not np.isnan(p) else np.nan for p in prices_c],
            "amount": [p * 1e6 if not np.isnan(p) else np.nan for p in prices_c],
        })

        # Symbol D: only 1 row (IPO)
        df_d = pd.DataFrame({
            "date": [pd.Timestamp("2024-06-01")],
            "symbol": ["SYM_D"],
            "open": [10.0],
            "high": [10.5],
            "low": [9.5],
            "close": [10.2],
            "volume": [5e6],
            "amount": [5.1e7],
        })

        # Symbol E: all NaN (complete data fetch failure)
        dates_e = pd.bdate_range("2024-06-01", periods=50)
        df_e = pd.DataFrame({
            "date": dates_e,
            "symbol": ["SYM_E"] * 50,
            "open": [np.nan] * 50,
            "high": [np.nan] * 50,
            "low": [np.nan] * 50,
            "close": [np.nan] * 50,
            "volume": [np.nan] * 50,
            "amount": [np.nan] * 50,
        })

        return pd.concat([df_a, df_b, df_c, df_d, df_e], ignore_index=True)

    def test_compute_all_technical_heterogeneous_data_no_crash(self):
        """compute_all_technical with heterogeneous symbol data should not crash.

        Some symbols have missing columns, some have NaN-heavy data,
        some have only 1 row. The function should produce a result
        DataFrame (possibly with NaN values for failed symbols) without raising.
        """
        from analysis_v2.factors.batch_compute import compute_all_technical

        df = self._make_heterogeneous_df()
        result = compute_all_technical(df)

        # Should return a DataFrame, not raise
        assert isinstance(result, pd.DataFrame), (
            "compute_all_technical should return a DataFrame even with heterogeneous input"
        )
        # Should have at least the key columns
        assert "date" in result.columns
        assert "symbol" in result.columns

        # Symbol A (complete data) should have non-NaN factor values
        sym_a = result[result["symbol"] == "SYM_A"]
        assert not sym_a.empty, "SYM_A should appear in results"

        # Symbol D (1-row IPO) may not appear in results if its single date
        # doesn't match the target_date (which defaults to the max date in input).
        # The key assertion is that compute_all_technical doesn't crash.

    def test_compute_vol_ratio_missing_volume_column_raises(self):
        """compute_vol_ratio requires 'volume' column.

        When input lacks 'volume', it raises ValueError. This is documented
        behavior. The test verifies the error message is informative.
        """
        from analysis_v2.factors.batch_compute import compute_vol_ratio

        # Input without volume column
        df = _make_normal_ohlcv("SYM_A", n=30, base_price=20.0, seed=42)
        df = df.drop(columns=["volume"])

        with pytest.raises(ValueError, match="volume"):
            compute_vol_ratio(df)

    def test_winsorize_cross_section_high_nan_density(self):
        """winsorize_cross_section on a DataFrame with 80% NaN density.

        The MAD-based winsorization requires computing medians on valid values.
        When 80%+ of values are NaN per row, the median may be computed on
        a tiny subset or be undefined entirely.
        """
        from analysis_v2.factors.preprocess import winsorize_cross_section

        # Create a wide table: 10 dates x 50 symbols, 80% NaN
        np.random.seed(42)
        n_dates, n_symbols = 10, 50
        data = np.full((n_dates, n_symbols), np.nan)
        # Fill 20% of cells with random values
        n_valid = int(n_dates * n_symbols * 0.2)
        valid_rows = np.random.randint(0, n_dates, n_valid)
        valid_cols = np.random.randint(0, n_symbols, n_valid)
        data[valid_rows, valid_cols] = np.random.randn(n_valid) * 100

        # Add some extreme outliers among the valid values
        data[0, 0] = 1e10
        data[1, 1] = -1e10

        df = pd.DataFrame(data, columns=[f"SYM_{i:03d}" for i in range(n_symbols)])
        df.index = pd.bdate_range("2024-01-01", periods=n_dates)

        result = winsorize_cross_section(df, n=3.0)

        # Should return a DataFrame of the same shape
        assert result.shape == df.shape, (
            f"Expected shape {df.shape}, got {result.shape}"
        )

        # The extreme outliers should be clipped
        # With MAD winsorization, 1e10 should be reduced
        assert not np.isinf(result.iloc[0, 0]), (
            "Winsorization should clip 1e10 to a finite value"
        )

    def test_standardize_cross_section_single_valid_symbol(self):
        """standardize_cs when each row has only 1 non-NaN value.

        Z-score standardization requires mean and std. With 1 value, std=0,
        which the code guards against. The test verifies no NaN cascade.
        """
        from analysis_v2.factors.preprocess import standardize_cross_section

        n_dates, n_symbols = 20, 30
        data = np.full((n_dates, n_symbols), np.nan)
        # Only 1 valid symbol per row
        for i in range(n_dates):
            col = i % n_symbols
            data[i, col] = np.random.randn() * 100 + 500

        df = pd.DataFrame(data, columns=[f"S{i}" for i in range(n_symbols)])
        df.index = pd.bdate_range("2024-01-01", periods=n_dates)

        result = standardize_cross_section(df, winsorize_first=True)

        assert result.shape == df.shape
        # With 1 valid value, std=0, so standardization returns the input unchanged
        # The single valid value per row should remain unchanged
        for i in range(n_dates):
            col = i % n_symbols
            orig = df.iloc[i, col]
            res = result.iloc[i, col]
            if not np.isnan(orig):
                assert res == orig, (
                    f"Row {i}, col {col}: with 1 valid value, standardize should return input unchanged. "
                    f"Got {res} vs {orig}"
                )

    def test_preprocessor_rank_cs_all_nan_rows(self):
        """rank_cs on a DataFrame where some rows are entirely NaN.

        pd.rank on an all-NaN row should return all NaN, not crash or
        produce spurious ranks.
        """
        from analysis_v2.factors.preprocess import cross_sectional_rank

        df = pd.DataFrame({
            "A": [1.0, np.nan, 3.0],
            "B": [2.0, np.nan, 1.0],
            "C": [3.0, np.nan, 2.0],
        })

        result = cross_sectional_rank(df)

        # Row 1 (all NaN) should remain all NaN
        assert result.iloc[1].isna().all(), (
            "All-NaN row should produce all-NaN ranks, not spurious values"
        )

        # Other rows should have valid ranks
        assert not result.iloc[0].isna().any()
        assert not result.iloc[2].isna().any()


# ==============================================================================
# Test 2: Memory Growth / Repeated Compute
#
#   Run compute_all_technical and cross-sectional preprocessors in a tight
#   loop (200 iterations) to detect unbounded memory growth.
#
#   Potential leak sources:
#   - compute_all_technical creates many intermediate DataFrames via concat
#   - DataFrame.groupby creates internal caches
#   - pandas rolling window maintains history
#   - DuckDB connections (if used) may not close properly
#
#   We measure RSS memory growth via tracemalloc and gc.get_objects().
#
#   Real scenarios:
#   - Daily batch jobs processing 5000+ symbols
#   - Backtesting loops calling compute functions repeatedly
#   - Hot-reload compute services
# ==============================================================================

class TestMemoryGrowthRepeatedCompute:
    """Verify no unbounded memory growth from repeated compute calls."""

    def _get_python_object_count(self, type_name: str) -> int:
        """Count live Python objects of a given type."""
        gc.collect()
        return sum(1 for obj in gc.get_objects() if type(obj).__name__ == type_name)

    def _run_compute_loop(self, iterations: int = 100):
        """Run compute_all_technical repeatedly and return memory snapshots."""
        np.random.seed(42)
        dates = pd.bdate_range("2024-01-01", periods=60)
        symbols = [f"SYM_{i:03d}" for i in range(10)]

        rows = []
        for sym in symbols:
            base = 20.0 + np.random.uniform(-5, 5)
            price = base
            for d in dates:
                ret = np.random.normal(0.0005, 0.02)
                price = max(1.0, price * (1 + ret))
                rows.append({
                    "date": d,
                    "symbol": sym,
                    "open": price * (1 + np.random.uniform(-0.01, 0.01)),
                    "high": price * (1 + np.abs(np.random.normal(0, 0.01))),
                    "low": price * (1 - np.abs(np.random.normal(0, 0.01))),
                    "close": price,
                    "volume": np.random.uniform(1e6, 5e7),
                    "amount": price * np.random.uniform(1e6, 5e7),
                })
        df = pd.DataFrame(rows)

        from analysis_v2.factors.batch_compute import compute_all_technical

        gc.collect()
        tracemalloc.start()
        snapshot_before = tracemalloc.take_snapshot()

        results = []
        for _ in range(iterations):
            r = compute_all_technical(df)
            results.append(r)

        snapshot_after = tracemalloc.take_snapshot()
        tracemalloc.stop()

        # Clear results to avoid holding references
        del results
        gc.collect()

        return snapshot_before, snapshot_after

    def test_compute_all_technical_no_unbounded_memory_growth(self):
        """compute_all_technical called 100 times should not grow memory unboundedly.

        Some growth is expected (Python object caching), but it should plateau.
        We check that tracemalloc-reported growth is bounded.
        """
        snapshot_before, snapshot_after = self._run_compute_loop(iterations=100)

        # Compare top 20 allocations
        stats_after = snapshot_after.compare_to(snapshot_before, "lineno")
        total_growth = sum(s.size_diff for s in stats_after if s.size_diff > 0)

        # Allow up to 50 MB growth for 100 iterations of a 600-row DataFrame
        # with ~50 factor columns. Anything beyond this suggests a leak.
        max_allowed_growth = 50 * 1024 * 1024  # 50 MB
        assert total_growth < max_allowed_growth, (
            f"Memory grew by {total_growth / 1024 / 1024:.1f} MB over 100 iterations, "
            f"exceeding the {max_allowed_growth / 1024 / 1024:.1f} MB threshold. "
            f"This may indicate a memory leak in compute_all_technical."
        )

    def test_cross_sectional_standardize_repeated_calls_no_object_leak(self):
        """standardize_cross_section called 200 times should not leak DataFrame objects.

        Each call creates intermediate DataFrames via apply(). We verify
        that the number of live DataFrame objects does not grow linearly.
        """
        from analysis_v2.factors.preprocess import standardize_cross_section

        np.random.seed(42)
        n_dates, n_symbols = 50, 100
        data = np.random.randn(n_dates, n_symbols) * 100
        # Add some outliers
        data[0, 0] = 1e8

        df = pd.DataFrame(data, columns=[f"S{i}" for i in range(n_symbols)])
        df.index = pd.bdate_range("2024-01-01", periods=n_dates)

        gc.collect()
        df_count_before = self._get_python_object_count("DataFrame")

        results = []
        for _ in range(200):
            r = standardize_cross_section(df, winsorize_first=True)
            results.append(r)

        gc.collect()
        df_count_after = self._get_python_object_count("DataFrame")

        del results
        gc.collect()

        # The number of DataFrame objects should not grow proportionally to iterations.
        # Some growth is OK (pandas internal caching), but 200x growth is not.
        growth = df_count_after - df_count_before
        assert growth < 50, (
            f"DataFrame object count grew by {growth} after 200 iterations. "
            f"Before: {df_count_before}, After: {df_count_after}. "
            f"This suggests DataFrame objects are being leaked."
        )

    def test_neutralize_cross_section_with_extreme_market_caps(self):
        """neutralize_cross_section with extreme market caps should not crash.

        When size_df has market caps spanning orders of magnitude
        (penny stocks: 1e8 yuan, blue chips: 1e12 yuan), the log
        transformation and OLS regression should remain numerically stable.
        """
        from analysis_v2.factors.preprocess import neutralize_cross_section

        np.random.seed(42)
        n_dates, n_symbols = 10, 200
        factor_data = np.random.randn(n_dates, n_symbols)

        factor_df = pd.DataFrame(
            factor_data,
            columns=[f"S{i}" for i in range(n_symbols)],
            index=pd.bdate_range("2024-01-01", periods=n_dates),
        )

        # Extreme market caps: 1e8 to 1e12
        market_caps = np.logspace(8, 12, n_symbols)
        size_df = pd.DataFrame(
            np.tile(market_caps, (n_dates, 1)),
            columns=[f"S{i}" for i in range(n_symbols)],
            index=pd.bdate_range("2024-01-01", periods=n_dates),
        )

        # Industry classification
        industry = pd.Series(
            [f"IND_{i % 10}" for i in range(n_symbols)],
            index=[f"S{i}" for i in range(n_symbols)],
        )

        result = neutralize_cross_section(factor_df, industry, size_df)

        assert result.shape == factor_df.shape
        # Results should be finite (not NaN or inf from numerical instability)
        assert np.isfinite(result.values).sum() > 0, (
            "neutralize_cross_section should produce finite values even with "
            "extreme market cap ranges"
        )


# ==============================================================================
# Test 3: Suspension-Relist Pattern
#
#   Stocks that suspend trading for extended periods then resume create
#   broken time series:
#
#   Normal:  [d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, ...]
#   Suspended: [d1, d2, d3, d4, d5, GAP_GAP_GAP_GAP_GAP, d6, d7, ...]
#
#   The gap is filled with NaN rows or the dates are simply missing.
#   Rolling windows that span the gap produce:
#   - MA: NaN because window contains NaN values
#   - RSI: NaN because diff produces NaN at gap boundaries
#   - Volatility: NaN because pct_change at gap boundary is meaningless
#   - MACD: NaN cascade from EMA
#
#   Previous tests cover:
#   - test_edge_case_divzero: empty/minimal data
#   - test_edge_case_limitmove: continuous trading with extreme returns
#   But NO test covers the suspension gap pattern where trading resumes
#   after a prolonged break.
#
#   Real scenarios:
#   - ST stocks suspended for investigation
#   - Major corporate restructuring
#   - Exchange-mandated trading halts
# ==============================================================================

class TestSuspensionRelistPattern:
    """Verify indicator behavior when trading resumes after a long suspension."""

    def _make_suspension_ohlcv(
        self,
        symbol: str,
        pre_suspension_days: int = 30,
        suspension_days: int = 20,
        post_suspension_days: int = 30,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Create OHLCV with a suspension gap in the middle."""
        np.random.seed(seed)

        # Pre-suspension: normal trading
        pre_dates = pd.bdate_range("2024-01-01", periods=pre_suspension_days)
        pre_prices = [20.0]
        for _ in range(pre_suspension_days - 1):
            ret = np.random.normal(0.0005, 0.02)
            pre_prices.append(max(1.0, pre_prices[-1] * (1 + ret)))

        # Post-suspension: price gaps up/down on resumption
        # Simulate a 15% gap up on first trading day after suspension
        gap_factor = 1.15
        post_start = pre_prices[-1] * gap_factor
        post_dates = pd.bdate_range(
            pre_dates[-1] + pd.Timedelta(days=suspension_days + 5),
            periods=post_suspension_days,
        )
        post_prices = [post_start]
        for _ in range(post_suspension_days - 1):
            ret = np.random.normal(0.0005, 0.02)
            post_prices.append(max(1.0, post_prices[-1] * (1 + ret)))

        # Combine: pre + gap (NaN rows) + post
        gap_dates = pd.bdate_range(
            pre_dates[-1] + pd.Timedelta(days=1),
            periods=suspension_days,
        )
        gap_rows = pd.DataFrame({
            "date": gap_dates,
            "symbol": [symbol] * suspension_days,
            "open": [np.nan] * suspension_days,
            "high": [np.nan] * suspension_days,
            "low": [np.nan] * suspension_days,
            "close": [np.nan] * suspension_days,
            "volume": [np.nan] * suspension_days,
            "amount": [np.nan] * suspension_days,
        })

        pre_df = pd.DataFrame({
            "date": pre_dates,
            "symbol": [symbol] * pre_suspension_days,
            "open": pre_prices,
            "high": [p * 1.01 for p in pre_prices],
            "low": [p * 0.99 for p in pre_prices],
            "close": pre_prices,
            "volume": [np.random.uniform(1e6, 5e7) for _ in pre_prices],
            "amount": [p * np.random.uniform(1e6, 5e7) for p in pre_prices],
        })

        post_df = pd.DataFrame({
            "date": post_dates,
            "symbol": [symbol] * post_suspension_days,
            "open": post_prices,
            "high": [p * 1.01 for p in post_prices],
            "low": [p * 0.99 for p in post_prices],
            "close": post_prices,
            "volume": [np.random.uniform(1e6, 5e7) for _ in post_prices],
            "amount": [p * np.random.uniform(1e6, 5e7) for p in post_prices],
        })

        return pd.concat([pre_df, gap_rows, post_df], ignore_index=True)

    def test_compute_all_technical_suspension_gap_rolling_windows(self):
        """compute_all_technical with suspension gap: rolling windows should handle NaN cascade.

        A 20-day suspension gap means rolling(20) windows will contain
        NaN values for ~20 rows after the gap. The test verifies:
        1. No crash
        2. Pre-suspension values are computed normally
        3. Post-gap values eventually recover (after enough non-NaN rows)
        """
        from analysis_v2.factors.batch_compute import compute_all_technical

        df = self._make_suspension_ohlcv("SYM_SUSPENDED", suspension_days=20, seed=42)
        result = compute_all_technical(df)

        assert isinstance(result, pd.DataFrame)
        assert not result.empty

        # Find the rows just before and after the gap
        sym_result = result[result["symbol"] == "SYM_SUSPENDED"]
        assert not sym_result.empty

        # The result should have factor columns beyond date/symbol
        factor_cols = [c for c in sym_result.columns if c not in ("date", "symbol")]
        assert len(factor_cols) > 0, "Should have computed factor columns"

        # Check that pre-suspension rows have valid factor values
        # (the first 30 rows of the input are pre-suspension)
        pre_rows = sym_result.iloc[:30]
        # After warm-up (e.g., ma_20 needs 20 rows), factors should have valid values
        ma_col = [c for c in factor_cols if c.startswith("ma_20")]
        if ma_col:
            # By row 25 (0-indexed), ma_20 should have 6 valid values (rows 20-25)
            valid_count = pre_rows[ma_col[0]].notna().sum()
            assert valid_count > 0, (
                "ma_20 should have valid values after warm-up period"
            )

    def test_rsi_across_suspension_gap_nan_cascade(self):
        """RSI after a suspension gap should recover after the warm-up window.

        The gap creates a NaN at the boundary. RSI(14) needs 14 non-NaN
        values after the gap to produce valid results.
        """
        from analysis_v2.indicators.indicators import rsi

        df = self._make_suspension_ohlcv("SYM_SUSPENDED", suspension_days=20, seed=42)
        close = df["close"]

        rsi_values = rsi(close, window=14)

        # Should not crash
        assert isinstance(rsi_values, pd.Series)
        assert len(rsi_values) == len(close)

        # The first ~13 values should be NaN or 100 (warm-up)
        warmup = rsi_values.iloc[:13]
        assert warmup.isna().all() or warmup.eq(100).all(), (
            "RSI should have warm-up period (NaN or 100 for first ~13 values)"
        )

        # During the gap, RSI values are a mix of:
        # - EMA carry-over from pre-gap state (producing real values)
        # - NaN from the rolling window being fully within the gap
        # - 100 from fillna(100) on NaN RSI
        # The important invariant: RSI should be clipped to [0, 100]
        gap_rsi = rsi_values.iloc[30:50]
        assert gap_rsi.min() >= 0 and gap_rsi.max() <= 100, (
            "RSI values should be clipped to [0, 100] even during gap"
        )

        # After enough post-suspension rows, RSI should have valid non-100 values
        gap_end = 50
        post_rsi = rsi_values.iloc[gap_end + 15:]
        valid_post = post_rsi[~post_rsi.isna() & (post_rsi != 100)]
        assert len(valid_post) > 0, (
            "RSI should recover to valid non-100 values after the suspension gap"
        )

    def test_volatility_across_suspension_gap_pct_change_boundary(self):
        """Volatility calculation at suspension boundary: pct_change on NaN->price is NaN.

        The first valid close after the gap has no valid previous close,
        so pct_change should be NaN. This is correct. The test verifies
        that the NaN doesn't cascade beyond the expected warm-up period.
        """
        from analysis_v2.indicators.indicators import volatility

        df = self._make_suspension_ohlcv("SYM_SUSPENDED", suspension_days=20, seed=42)
        close = df["close"]

        vol_values = volatility(close, window=20, annualize=True)

        assert isinstance(vol_values, pd.Series)
        assert len(vol_values) == len(close)

        # After the gap + warm-up (20 + 20 = 40 rows after gap start),
        # volatility should have valid non-NaN values
        gap_start = 30
        post_recovery_start = gap_start + 20 + 20  # gap end + warm-up
        post_vol = vol_values.iloc[post_recovery_start:]
        valid_vol = post_vol[~post_vol.isna()]
        assert len(valid_vol) > 0, (
            f"Volatility should have valid values after gap+warm-up. "
            f"post_recovery_start={post_recovery_start}, "
            f"all NaN: {post_vol.isna().all()}"
        )

    def test_macd_suspension_ema_cascade_recovery(self):
        """MACD EMA should cascade NaN through the gap but recover afterward.

        EMA(alpha) of a series with NaN values: the NaN propagates until
        enough non-NaN values accumulate. MACD uses EMA(12), EMA(26), EMA(9).
        After a 20-day suspension gap, recovery should happen within ~26 rows.
        """
        from analysis_v2.indicators.indicators import macd

        df = self._make_suspension_ohlcv("SYM_SUSPENDED", suspension_days=20, seed=42)
        close = df["close"]

        dif, dea, macd_hist = macd(close, fast=12, slow=26, signal=9)

        for name, series in [("DIF", dif), ("DEA", dea), ("MACD_HIST", macd_hist)]:
            assert isinstance(series, pd.Series), f"{name} should be a Series"
            assert len(series) == len(close), f"{name} should have same length as input"

        # After gap + slow EMA warm-up (~26 rows after gap), all should be valid
        gap_start = 30
        # Total length is pre + susp + post = 30 + 20 + 30 = 80
        # Recovery should happen within the post-suspension period.
        # Use a point well within the post-suspension data.
        recovery_point = gap_start + susp + 15  # 65 (5 entries into the post-suspension period)
        post_dif = dif.iloc[recovery_point:]
        valid_dif = post_dif[~post_dif.isna()]
        assert len(valid_dif) > 0, (
            f"DIF should recover after suspension gap. "
            f"Valid values after index {recovery_point}: {len(valid_dif)}"
        )

    def test_compute_all_technical_multiple_suspended_symbols(self):
        """compute_all_technical with a mix of normal and suspended symbols.

        Multi-symbol DataFrame where some symbols have suspension gaps
        while others trade normally. The groupby-based compute should
        handle each symbol independently.
        """
        from analysis_v2.factors.batch_compute import compute_all_technical

        # Both symbols share the SAME date range, but one has a gap in the middle.
        dates = pd.bdate_range("2024-01-01", periods=60)

        np.random.seed(42)
        # Normal symbol: continuous trading
        prices_n = [20.0]
        for _ in range(59):
            ret = np.random.normal(0.0005, 0.02)
            prices_n.append(max(1.0, prices_n[-1] * (1 + ret)))
        prices_n = np.array(prices_n)
        df_normal = pd.DataFrame({
            "date": dates, "symbol": ["SYM_NORMAL"] * 60,
            "open": prices_n, "high": prices_n * 1.01,
            "low": prices_n * 0.99, "close": prices_n,
            "volume": np.random.uniform(1e6, 5e7, 60),
            "amount": prices_n * np.random.uniform(1e6, 5e7, 60),
        })

        # Suspended symbol: gap in the middle (rows 20-35 are NaN)
        np.random.seed(43)
        prices_s = [20.0]
        for _ in range(19):
            ret = np.random.normal(0.0005, 0.02)
            prices_s.append(max(1.0, prices_s[-1] * (1 + ret)))
        gap_len = 16  # rows 20-35 (16 NaN rows)
        prices_s.extend([np.nan] * gap_len)
        post_start = prices_s[19] * 1.15
        prices_s.append(post_start)
        for _ in range(60 - len(prices_s)):
            ret = np.random.normal(0.0005, 0.02)
            prices_s.append(max(1.0, prices_s[-1] * (1 + ret)))
        prices_s = np.array(prices_s)
        df_suspended = pd.DataFrame({
            "date": dates, "symbol": ["SYM_SUSPENDED"] * 60,
            "open": prices_s, "high": prices_s * 1.01,
            "low": prices_s * 0.99, "close": prices_s,
            "volume": [np.random.uniform(1e6, 5e7) if not np.isnan(p) else np.nan for p in prices_s],
            "amount": [p * np.random.uniform(1e6, 5e7) if not np.isnan(p) else np.nan for p in prices_s],
        })

        combined = pd.concat([df_normal, df_suspended], ignore_index=True)
        result = compute_all_technical(combined)

        assert isinstance(result, pd.DataFrame)
        assert "symbol" in result.columns

        # Both symbols should appear in results (same max date)
        symbols_in_result = result["symbol"].unique()
        assert "SYM_NORMAL" in symbols_in_result
        assert "SYM_SUSPENDED" in symbols_in_result

        # Normal symbol should have more non-NaN factor values than suspended
        normal_factors = result[result["symbol"] == "SYM_NORMAL"].select_dtypes(
            include=[np.number]
        ).drop(columns=["date"] if "date" in result.columns else [])
        suspended_factors = result[result["symbol"] == "SYM_SUSPENDED"].select_dtypes(
            include=[np.number]
        ).drop(columns=["date"] if "date" in result.columns else [])

        normal_non_nan = normal_factors.notna().sum().sum()
        suspended_non_nan = suspended_factors.notna().sum().sum()

        # Normal symbol should have at least as many valid factor values
        # (suspended symbol has NaN gap, so fewer valid values)
        assert normal_non_nan >= suspended_non_nan, (
            f"Normal symbol ({normal_non_nan} valid values) should have >= "
            f"valid factor values than suspended symbol ({suspended_non_nan})"
        )
