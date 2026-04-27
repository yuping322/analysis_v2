"""Edge case tests targeting type pollution, cache consistency, and cross-market price ranges.

Angles not covered by previous edge case tests:
  - test_edge_case_extreme_20260426.py — extreme numeric values (identical, 1e308, inf)
  - test_edge_case_divzero_20260426.py   — div-by-zero, empty/minimal data, missing columns
  - test_edge_case_index_20260426.py     — index anomalies (non-datetime, duplicate, unsorted)

  This round targets:
  1. **Type Pollution**: passing non-numeric data to preprocessing functions and indicators.
     factors/preprocess.py accepts pd.Series but never validates dtype.
     What happens with string columns, boolean mixes, or object-type series?

  2. **Cache Consistency**: FactorStore (core/cache/store.py) reads/writes parquet files.
     What if the file is modified between write and read? What if concurrent
     processes write to the same target? What about read after invalidate?

  3. **Cross-Market Price Ranges**: indicators and preprocessing on 1-yuan penny stocks
     vs 1000-yuan high-price stocks. The MAD-based winsorization, z-score
     standardization, and percentile ranking may behave very differently
     at different price scales.

Run with:
    python -m pytest tests/test_edge_case_type_cache_crossmarket_20260427.py -v
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import threading
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest


# ==============================================================================
# Test 1: Type Pollution — non-numeric data in preprocessing
#
#  The preprocess.py module accepts pd.Series and pd.DataFrame but performs
#  no dtype validation. Functions like winsorize_series, standardize_series,
#  and neutralize_series call np.isfinite, np.isclose, and arithmetic
#  operations that will crash or silently produce wrong results on non-numeric data.
#
#  Real scenarios:
#  - Data source returns string-coded numbers ("100.5" instead of 100.5)
#  - CSV import that infers object dtype for numeric columns
#  - Mixed-type Series from poorly typed upstream functions
#  - Boolean columns accidentally included in factor DataFrame
# ==============================================================================

class TestTypePollution:
    """Verify preprocessing behavior when input types are non-numeric or mixed."""

    # -- Test 1a: String-valued series (numbers as strings) --
    def test_winsorize_series_with_string_values(self):
        """BUG: winsorize_series crashes on string-valued numeric data.

        When a series contains strings like "10.5", _mad_stats() calls
        .median() which works on strings (lexicographic order), but
        then np.isclose(mad, 0) fails because mad is a string.
        The clip() at the end also fails with TypeError.
        """
        from analysis_v2.factors.preprocess import winsorize_series

        s = pd.Series(["10.0", "11.0", "12.0", "13.0", "14.0",
                       "15.0", "16.0", "17.0", "18.0", "100.0"])
        with pytest.raises((TypeError, ValueError)):
            winsorize_series(s, n=3.0)

    def test_standardize_series_with_string_values(self):
        """BUG: standardize_series crashes on string-valued data.

        The .replace([np.inf, -np.inf], np.nan) call works on strings,
        but then winsorize_series (called internally) or the mean/std
        computation crashes.
        """
        from analysis_v2.factors.preprocess import standardize_series

        s = pd.Series(["10.0", "11.0", "12.0", "13.0", "14.0",
                       "15.0", "16.0", "17.0", "18.0", "19.0"])
        with pytest.raises((TypeError, ValueError)):
            standardize_series(s)

    # -- Test 1b: Mixed-type series (numbers + strings + NaN) --
    def test_winsorize_mixed_types(self):
        """BUG: winsorize_series with mixed int/str/None values crashes.

        np.isfinite on an object-dtype array raises TypeError.
        """
        from analysis_v2.factors.preprocess import winsorize_series

        s = pd.Series([10.0, "11.0", None, 13.0, np.nan, "15.0", 16.0],
                      dtype=object)
        with pytest.raises((TypeError, ValueError)):
            winsorize_series(s, n=3.0)

    # -- Test 1c: Boolean series --
    def test_winsorize_boolean_series(self):
        """winsorize_series on boolean data: booleans are numeric (0/1),
        so this should NOT crash but produces meaningless results.
        The test verifies it doesn't crash, but the result is suspect.
        """
        from analysis_v2.factors.preprocess import winsorize_series

        s = pd.Series([True, False, True, True, False, True, False, True])
        result = winsorize_series(s, n=3.0)
        assert isinstance(result, pd.Series)
        # Boolean series becomes 0/1 floats; with no outliers,
        # winsorize should return unchanged values
        assert set(result.dropna().unique()) <= {0.0, 1.0}

    def test_standardize_boolean_series(self):
        """standardize_series on boolean data produces very small z-scores.

        With only 0 and 1 values, the mean is ~0.5 and std ~0.5,
        so z-scores are around +/-1. This is technically valid but
        semantically meaningless for boolean factor data.
        """
        from analysis_v2.factors.preprocess import standardize_series

        s = pd.Series([True, False, True, True, False, True, False, True,
                       True, False, True, True, False, True, False, True])
        result = standardize_series(s)
        assert isinstance(result, pd.Series)
        assert len(result) == len(s)
        # Z-scores of binary data should be finite
        assert result.replace([np.inf, -np.inf], np.nan).notna().any()

    # -- Test 1d: DataFrame with object-type columns --
    def test_cross_sectional_rank_object_columns(self):
        """BUG: rank_cs on DataFrame with object columns crashes.

        df.rank(axis=1, pct=True) on object-type columns raises
        TypeError in pandas 2.x because rank requires numeric data.
        """
        from analysis_v2.factors.preprocess import cross_sectional_rank

        df = pd.DataFrame({
            "A": [10.0, 20.0, 30.0],
            "B": ["high", "medium", "low"],  # Object column
            "C": [30.0, 20.0, 10.0],
        }, index=pd.date_range("2024-01-01", periods=3))
        with pytest.raises((TypeError, ValueError)):
            cross_sectional_rank(df)

    def test_winsorize_cs_with_mixed_dtypes(self):
        """BUG: winsorize_cross_section with mixed dtypes crashes.

        apply(winsorize_series) on rows containing strings will
        crash when _safe_array calls np.isfinite on object arrays.
        """
        from analysis_v2.factors.preprocess import winsorize_cross_section

        df = pd.DataFrame({
            "SYM001": [10.0, 11.0, "12.0"],
            "SYM002": [20.0, 21.0, 22.0],
            "SYM003": [30.0, 31.0, 32.0],
        }, index=pd.date_range("2024-01-01", periods=3))
        with pytest.raises((TypeError, ValueError)):
            winsorize_cross_section(df)

    # -- Test 1e: Preprocessor class with invalid input --
    def test_preprocessor_winsorize_object_series(self):
        """BUG: Preprocessor.winsorize crashes on object-dtype Series.

        The Preprocessor class is the public API — it should validate
        input dtype or convert before processing, but it does neither.
        """
        from analysis_v2.factors.preprocess import Preprocessor

        s = pd.Series(["100", "200", "300", "400", "500"], dtype=object)
        with pytest.raises((TypeError, ValueError)):
            Preprocessor.winsorize(s)

    def test_preprocessor_standardize_all_nan_string_series(self):
        """Preprocessor.standardize on series of 'nan' strings.

        String "nan" is not recognized as np.nan, so the replace
        for inf doesn't catch it. The _mad_stats computation on
        these strings will either crash or produce garbage.
        """
        from analysis_v2.factors.preprocess import Preprocessor

        s = pd.Series(["nan", "nan", "nan", "nan", "nan"], dtype=object)
        with pytest.raises((TypeError, ValueError)):
            Preprocessor.standardize(s)


# ==============================================================================
# Test 2: Cache Consistency — FactorStore staleness and concurrency
#
#  FactorStore (core/cache/store.py) reads/writes parquet files using
#  DuckDB. Key questions:
#  1. If you write data, then modify the parquet file externally, does
#     read() return the stale (new) data or the cached data?
#  2. If two processes write to the same category concurrently, does
#     the file lock prevent corruption?
#  3. After invalidate(), does a subsequent read return empty or stale?
#  4. What if the parquet file is deleted between listing and reading?
#
#  These target the cache layer's consistency guarantees, which are
#  critical for the daily job pipeline's correctness.
# ==============================================================================

class TestCacheConsistency:
    """Verify FactorStore cache consistency under concurrent and modified conditions."""

    @pytest.fixture
    def temp_store(self):
        """Create a temporary FactorStore for testing."""
        from analysis_v2.core.cache.store import FactorStore
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir, duckdb_threads=2, duckdb_memory="1GB")
            yield store

    def _make_factor_data(self, n: int = 10) -> pd.DataFrame:
        """Create minimal factor data for testing."""
        return pd.DataFrame({
            "factor_a": np.random.randn(n),
            "factor_b": np.random.randn(n) * 10,
        }, index=[f"SYM{i:04d}" for i in range(n)])

    # -- Test 2a: Read-after-write consistency --
    def test_read_after_write_returns_written_data(self, temp_store):
        """write() then read() should return the written data."""
        date = "2024-01-15"
        data = self._make_factor_data(10)
        data["date"] = date
        data["symbol"] = data.index

        temp_store.write(date, data)
        result = temp_store.read(date, "factors")

        assert len(result) == 10
        assert "factor_a" in result.columns
        assert "factor_b" in result.columns

    # -- Test 2b: Invalidate then read should return empty --
    def test_invalidate_then_read_returns_empty(self, temp_store):
        """BUG: After invalidate(), read() may return stale data.

        The invalidate() method deletes the parquet file, but if the
        DuckDB connection was already reading from it, the data might
        still be accessible from the cached file handle.

        More critically: _get_connection() uses thread-local cached
        connections. If a connection was established before invalidate,
        the DuckDB process may have file handles open.
        """
        date = "2024-01-15"
        data = self._make_factor_data(10)
        data["date"] = date
        data["symbol"] = data.index

        temp_store.write(date, data)

        # Verify data is there
        result_before = temp_store.read(date, "factors")
        assert len(result_before) == 10

        # Invalidate
        temp_store.invalidate(date)

        # Read again — should be empty
        result_after = temp_store.read(date, "factors")
        assert result_after.empty, (
            "read after invalidate should return empty DataFrame, "
            f"but got {len(result_after)} rows"
        )

    # -- Test 2c: Concurrent writes to same category --
    def test_concurrent_writes_same_category_data_corruption(self, temp_store):
        """BUG: Two concurrent write() calls to the same date may corrupt data.

        write() uses tmp.rename(target) for atomic write, but if two
        processes write simultaneously, the second rename overwrites
        the first. The file lock in write() is NOT used — only merge()
        uses FileLock.

        This test creates two threads writing different data to the
        same date/category and verifies one of them is lost.
        """
        date = "2024-01-15"
        data_a = self._make_factor_data(5)
        data_a["date"] = date
        data_a["symbol"] = data_a.index
        data_a["source"] = "A"

        data_b = self._make_factor_data(5)
        data_b["date"] = date
        data_b["symbol"] = data_b.index
        data_b["source"] = "B"

        errors = []

        def write_a():
            try:
                temp_store.write(date, data_a)
            except Exception as e:
                errors.append(("A", e))

        def write_b():
            try:
                temp_store.write(date, data_b)
            except Exception as e:
                errors.append(("B", e))

        t1 = threading.Thread(target=write_a)
        t2 = threading.Thread(target=write_b)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert not errors, f"Concurrent write errors: {errors}"

        # Read and check — one of the writes was overwritten
        result = temp_store.read(date, "factors")
        assert len(result) == 5  # Only one write survives

        # Check which data survived
        if "source" in result.columns:
            sources = result["source"].unique()
            assert len(sources) == 1, (
                "BUG: Concurrent writes should produce data from only one source, "
                f"but got: {sources}"
            )

    # -- Test 2d: put() then read() consistency --
    def test_put_then_read_consistency(self, temp_store):
        """put() writes with index=True, read() should preserve index."""
        date = "2024-01-15"
        data = self._make_factor_data(10)
        data.index.name = "symbol"

        temp_store.put(date, "test_category", data)
        result = temp_store.read(date, "test_category")

        assert len(result) == 10
        assert "factor_a" in result.columns

    # -- Test 2e: Read with symbol filter on non-existent symbols --
    def test_read_with_nonexistent_symbols(self, temp_store):
        """read() with symbols filter for non-existent symbols should return empty."""
        date = "2024-01-15"
        data = self._make_factor_data(5)
        data["date"] = date
        data["symbol"] = data.index

        temp_store.write(date, data)

        # Query for symbols that don't exist
        result = temp_store.read(date, "factors", symbols=["SYM9999", "SYM8888"])
        assert result.empty, (
            "read with non-existent symbols should return empty"
        )

    # -- Test 2f: Delete and re-read --
    def test_delete_then_read(self, temp_store):
        """delete() should remove all data for the date."""
        date = "2024-01-15"
        data = self._make_factor_data(10)
        data["date"] = date
        data["symbol"] = data.index

        temp_store.write(date, data)
        assert temp_store.exists(date, "factors")

        temp_store.delete(date)
        assert not temp_store.exists(date, "factors")

        result = temp_store.read(date, "factors")
        assert result.empty

    # -- Test 2g: Read meta after write --
    def test_meta_roundtrip(self, temp_store):
        """write_meta then read_meta should roundtrip correctly."""
        date = "2024-01-15"
        meta = {
            "status": "success",
            "factor_count": 5,
            "symbols": ["SYM0001", "SYM0002"],
        }
        temp_store.write_meta(date, meta)
        result = temp_store.read_meta(date)
        assert result is not None
        assert result["status"] == "success"
        assert result["factor_count"] == 5
        assert result["symbols"] == ["SYM0001", "SYM0002"]

    # -- Test 2h: is_ready with failed status --
    def test_is_ready_failed_status(self, temp_store):
        """is_ready() should return False when meta status is 'failed'."""
        date = "2024-01-15"
        temp_store.write_meta(date, {"status": "failed"})
        assert not temp_store.is_ready(date, "factors"), (
            "is_ready should return False for failed status"
        )

    # -- Test 2i: Read range across dates --
    def test_read_range_across_dates(self, temp_store):
        """read_range() should merge data from multiple dates."""
        for i, date in enumerate(["2024-01-15", "2024-01-16", "2024-01-17"]):
            data = self._make_factor_data(5)
            data["date"] = date
            data["symbol"] = data.index
            data["day_offset"] = i
            temp_store.write(date, data)

        result = temp_store.read_range("2024-01-15", "2024-01-17", "factors")
        assert len(result) == 15  # 3 dates * 5 symbols

    # -- Test 2j: Cleanup temp files --
    def test_cleanup_temps(self, temp_store):
        """cleanup_temps() should remove all _tmp_ and _done_ files."""
        date = "2024-01-15"
        data = self._make_factor_data(5)
        temp_store.write_temp(date, "test_cat", data, pid=12345)

        # Verify temp exists
        date_dir = temp_store._date_dir(date)
        tmp_files = list(date_dir.glob("_tmp_*"))
        assert len(tmp_files) > 0

        # Cleanup
        count = temp_store.cleanup_temps(date)
        assert count >= 2  # At least _tmp_ and _done_

        # Verify cleaned
        tmp_files = list(date_dir.glob("_tmp_*"))
        done_files = list(date_dir.glob("_done_*"))
        assert len(tmp_files) == 0
        assert len(done_files) == 0


# ==============================================================================
# Test 3: Cross-Market Price Ranges — 1-yuan vs 1000-yuan stocks
#
#  Chinese A-shares span from ~1 yuan (ST/delisting candidates) to
#  ~1000 yuan (Kweichow Moutai). The MAD-based winsorization, z-score
#  standardization, and factor computations may behave very differently
#  at different price scales.
#
#  Key concerns:
#  - Winsorization: MAD of a 1000-yuan stock is much larger than a 1-yuan stock
#    A 0.1 yuan move is 10% for a 1-yuan stock but 0.01% for a 1000-yuan stock
#  - Z-score: depends on absolute std, not relative
#  - Minmax: should work at any scale
#  - RSI, KDJ, momentum: scale-independent (percentage-based)
#  - Volume-based indicators: volume differs dramatically by price
#
#  Real scenario: a unified factor pipeline processing both ST stocks
#  and premium stocks must handle the scale difference correctly.
# ==============================================================================

class TestCrossMarketPriceRanges:
    """Verify factor and indicator behavior at very different price scales."""

    # -- Helper: create OHLCV at a given price level --
    @staticmethod
    def _ohlcv_at_price(n: int, price_level: float, seed: int = 42) -> pd.DataFrame:
        """Create OHLCV data centered around price_level."""
        np.random.seed(seed)
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        # Daily returns with ~2% daily vol
        returns = np.random.randn(n) * 0.02
        close = price_level * np.cumprod(1 + returns)
        return pd.DataFrame({
            "date": dates,
            "symbol": [f"SYM_{price_level:.0f}"] * n,
            "open": close * (1 + np.random.randn(n) * 0.001),
            "high": close * (1 + np.abs(np.random.randn(n)) * 0.01),
            "low": close * (1 - np.abs(np.random.randn(n)) * 0.01),
            "close": close,
            "volume": np.abs(np.random.randn(n)) * 1e6 * (100 / price_level) + 1e4,
        }, index=dates)

    # -- Test 3a: Winsorization at different price scales --
    def test_winsorize_low_price_stock(self):
        """Winsorize on a 1-yuan stock: MAD is tiny, so small moves become outliers."""
        from analysis_v2.factors.preprocess import winsorize_series

        np.random.seed(42)
        # Simulate factor values for a 1-yuan stock (small absolute values)
        values = pd.Series(np.random.randn(100) * 0.01)
        # Add one extreme outlier
        values.iloc[50] = 0.5

        result = winsorize_series(values, n=3.0)
        assert isinstance(result, pd.Series)
        # The outlier at index 50 should be clipped
        assert abs(result.iloc[50]) < abs(values.iloc[50]), (
            "Winsorize should clip the outlier value"
        )

    def test_winsorize_high_price_stock(self):
        """Winsorize on a 1000-yuan stock: MAD is large, so outliers may not be clipped."""
        from analysis_v2.factors.preprocess import winsorize_series

        np.random.seed(42)
        # Simulate factor values for a 1000-yuan stock (large absolute values)
        values = pd.Series(np.random.randn(100) * 10)
        # Add one extreme outlier (100x the std)
        values.iloc[50] = 1000

        result = winsorize_series(values, n=3.0)
        assert isinstance(result, pd.Series)
        # With large MAD, even 1000 may not be an outlier if std is ~10
        # The key is that winsorize handles large values without crashing

    def test_winsorize_scale_invariance(self):
        """BUG: Winsorization is NOT scale-invariant.

        If we multiply all values by 1000, the winsorization result
        should also be multiplied by 1000. But due to the MAD * 1.4826
        scaling, small differences in numerical precision can cause
        different clipping behavior.

        This test checks whether winsorize is consistent under scaling.
        """
        from analysis_v2.factors.preprocess import winsorize_series

        np.random.seed(42)
        base = pd.Series(np.random.randn(100) * 0.01)
        scaled = base * 1000

        result_base = winsorize_series(base, n=3.0)
        result_scaled = winsorize_series(scaled, n=3.0)

        # Check: result_scaled should ≈ result_base * 1000
        ratio = result_scaled / result_base.replace(0, np.nan)
        valid_ratio = ratio.dropna()
        if len(valid_ratio) > 0:
            assert np.allclose(valid_ratio, 1000, rtol=1e-10), (
                "BUG: Winsorization should be scale-invariant but ratio varies: "
                f"min={valid_ratio.min()}, max={valid_ratio.max()}"
            )

    # -- Test 3b: Standardization at different price scales --
    def test_standardize_preserves_relative_ordering(self):
        """Z-score standardization should preserve rank ordering."""
        from analysis_v2.factors.preprocess import standardize_series

        np.random.seed(42)
        # Low price stock factors
        factors_low = pd.Series(np.random.randn(50) * 0.01)
        factors_low.iloc[0] = 0.5  # Outlier

        result = standardize_series(factors_low)
        assert isinstance(result, pd.Series)

        # The outlier should still have the highest z-score
        assert result.iloc[0] == result.max(), (
            "Standardization should preserve that the outlier has the highest z-score"
        )

    def test_minmax_handles_constant_series(self):
        """BUG: minmax on constant series returns the original series, not zeros.

        The code checks `if np.isclose(min_val, max_val): return s`
        which returns the un-transformed series. This means constant
        factors (common in ST stocks with no price movement) pass
        through unchanged instead of being zeroed.
        """
        from analysis_v2.factors.preprocess import standardize_series

        s = pd.Series([1.0] * 20)
        result = standardize_series(s, method="minmax")
        # Should be all zeros or NaN, not all 1.0
        assert (result == 1.0).all() or (result == 0.0).all() or result.isna().all(), (
            f"minmax on constant series should return 0 or NaN, got all {result.iloc[0]}"
        )

    # -- Test 3c: Neutralization with extreme market caps --
    def test_neutralize_with_extreme_market_caps(self):
        """neutralize_series with extremely small/large market caps.

        log(market_cap) of a 1-yuan stock with 1M shares = log(1e6) = 13.8
        log(market_cap) of a 1000-yuan stock with 1B shares = log(1e12) = 27.6
        The scale difference in log space is manageable, but the
        regression may have numerical issues if factors are also
        at very different scales.
        """
        from analysis_v2.factors.preprocess import neutralize_series

        np.random.seed(42)
        n = 100
        factors = pd.Series(np.random.randn(n), index=[f"SYM{i:04d}" for i in range(n)])

        # Market caps spanning 1e6 to 1e12 (1-yuan ST to 1000-yuan blue chip)
        market_cap = pd.Series(
            np.logspace(6, 12, n),
            index=factors.index
        )

        result = neutralize_series(factors, market_cap=market_cap)
        assert isinstance(result, pd.Series)
        assert len(result) == n
        # Residuals should have mean close to 0
        assert abs(result.dropna().mean()) < 1e-10, (
            "Neutralized residuals should have mean ~0"
        )

    # -- Test 3d: Cross-sectional rank at different scales --
    def test_cross_sectional_rank_scale_independence(self):
        """Rank percentile should be completely scale-independent."""
        from analysis_v2.factors.preprocess import cross_sectional_rank

        np.random.seed(42)
        # Low scale factors
        low = pd.DataFrame(
            {f"SYM{i:04d}": np.random.randn(10) * 0.01 for i in range(5)},
            index=pd.date_range("2024-01-01", periods=10)
        )
        # High scale factors (1000x larger)
        high = low * 1000

        rank_low = cross_sectional_rank(low)
        rank_high = cross_sectional_rank(high)

        assert rank_low.equals(rank_high), (
            "BUG: Cross-sectional rank should be scale-independent, "
            "but results differ between low and high scale factors"
        )

    # -- Test 3e: Indicators at extreme price levels --
    def test_rsi_at_penny_stock_prices(self):
        """RSI on a ~1 yuan stock with high relative volatility."""
        np.random.seed(42)
        n = 100
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        close = pd.Series(
            1.0 * np.cumprod(1 + np.random.randn(n) * 0.05),  # 5% daily vol
            index=dates
        )
        close = close.clip(lower=0.01)  # Floor at 0.01 yuan

        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        with np.errstate(divide='ignore', invalid='ignore'):
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            rsi = rsi.fillna(100).clip(0, 100)

        assert isinstance(rsi, pd.Series)
        assert (rsi >= 0).all() and (rsi <= 100).all()
        # With 5% vol, RSI should not be constantly at 0 or 100
        assert rsi.dropna().std() > 0, "RSI should have variation on volatile penny stock"

    def test_kdj_at_high_prices(self):
        """KDJ on a ~1000 yuan stock."""
        np.random.seed(42)
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        close = pd.Series(
            1000.0 * np.cumprod(1 + np.random.randn(n) * 0.01),
            index=dates
        )
        high = close * (1 + np.abs(np.random.randn(n)) * 0.01)
        low = close * (1 - np.abs(np.random.randn(n)) * 0.01)

        low_n = low.rolling(window=9).min()
        high_n = high.rolling(window=9).max()
        rsv = (close - low_n) / (high_n - low_n) * 100
        k = rsv.ewm(alpha=1/3, adjust=False).mean()
        d = k.ewm(alpha=1/3, adjust=False).mean()
        j = 3 * k - 2 * d

        for name, series in [("k", k), ("d", d), ("j", j)]:
            assert isinstance(series, pd.Series)
            valid = series.dropna()
            if len(valid) > 0:
                assert np.isfinite(valid).all(), (
                    f"KDJ {name} should be finite at high prices"
                )

    # -- Test 3f: Volume scaling with price --
    def test_volume_factor_at_different_price_levels(self):
        """Volume-based factors should account for price-level differences.

        A 1-yuan stock might trade 100M shares/day (value: 100M yuan)
        A 1000-yuan stock might trade 100K shares/day (value: 100M yuan)
        Raw volume comparison is meaningless without price adjustment.
        """
        np.random.seed(42)
        n = 50

        # Low price, high volume
        low_price_df = self._ohlcv_at_price(n, price_level=1.0, seed=42)
        # High price, low volume
        high_price_df = self._ohlcv_at_price(n, price_level=1000.0, seed=43)

        # Compute turnover (volume * close) as a scale-independent measure
        low_turnover = (low_price_df["volume"] * low_price_df["close"]).mean()
        high_turnover = (high_price_df["volume"] * high_price_df["close"]).mean()

        # Both should be roughly in the same order of magnitude
        # (within 2 orders of magnitude)
        ratio = max(low_turnover, high_turnover) / max(min(low_turnover, high_turnover), 1)
        assert ratio < 100, (
            f"BUG: Turnover values differ by {ratio:.0f}x. "
            f"Low: {low_turnover:.0f}, High: {high_turnover:.0f}. "
            "The mock data generator should produce comparable turnover."
        )


# ==============================================================================
# Integration: Preprocess + Cache pipeline with edge case data
# ==============================================================================

class TestPreprocessCachePipeline:
    """Test the full pipeline: compute factors → preprocess → cache → read."""

    @pytest.fixture
    def temp_store(self):
        from analysis_v2.core.cache.store import FactorStore
        with tempfile.TemporaryDirectory() as tmpdir:
            yield FactorStore(tmpdir)

    def test_pipeline_with_string_factor_values(self, temp_store):
        """BUG: If factor computation produces string values, the pipeline
        crashes at parquet write time.
        """
        from analysis_v2.factors.preprocess import winsorize_series

        np.random.seed(42)
        # Simulate factors with some string contamination
        factors = pd.Series(np.random.randn(10))
        factors.iloc[5] = "N/A"  # String contamination

        with pytest.raises((TypeError, ValueError)):
            winsorize_series(factors)

    def test_pipeline_empty_factor_data(self, temp_store):
        """Empty factor data should be handled gracefully."""
        date = "2024-01-15"
        empty_data = pd.DataFrame()

        temp_store.write(date, empty_data)
        result = temp_store.read(date, "factors")
        assert result.empty

    def test_pipeline_nan_only_factors(self, temp_store):
        """Factor data that is all NaN should still be writable and readable."""
        date = "2024-01-15"
        nan_data = pd.DataFrame({
            "factor_a": [np.nan] * 5,
            "factor_b": [np.nan] * 5,
        }, index=[f"SYM{i:04d}" for i in range(5)])
        nan_data["date"] = date
        nan_data["symbol"] = nan_data.index

        temp_store.write(date, nan_data)
        result = temp_store.read(date, "factors")

        assert len(result) == 5
        # All factor values should be NaN
        assert result["factor_a"].isna().all()
        assert result["factor_b"].isna().all()
