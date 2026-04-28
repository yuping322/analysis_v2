"""Edge case tests targeting type pollution, cache consistency, and extreme value combinations.

Angle 1: 类型污染 — 传入非数值类型列、boolean 类型、object dtype
  ExpressionFactor._build_context assumes columns like 'close', 'volume' are numeric.
  If a DataFrame has string/object columns (e.g. from CSV import errors), operations like
  `close + 1` or `np.log(close)` may produce unexpected results or cryptic errors.

Angle 2: 缓存一致性 — 修改底层数据后缓存是否返回过期结果
  DataCache stores references to DataFrames. If the caller mutates the cached DataFrame,
  subsequent cache.get() calls return the mutated data, not the original. This tests
  whether the `cached_fetch` decorator's `.copy()` on return is sufficient protection.

Angle 3: 极端数值组合 — 极大值、极小值、全 Inf、NaN 孤岛
  Rolling computations (std, mean) on extreme floats may overflow to inf or collapse to NaN.
  Winsorize with all-Inf columns produces NaN bounds. Standardize with a single non-NaN value
  among NaNs produces division by zero.

Run with:
    python -m pytest tests/test_edge_case_type_pollution_cache_extreme_20260428.py -v
"""

from __future__ import annotations

import threading
import time
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.base import (
    ExpressionFactor,
    FactorBase,
    FactorRegistry,
    FactorComputeError,
)
from analysis_v2.core.cache.memory import DataCache, make_cache_key, cached_fetch
from analysis_v2.factors.preprocess import winsorize_series, standardize_series


# ==============================================================================
# Angle 1: Type Pollution — non-numeric columns in expression context
# ==============================================================================


def _make_ohlcv_with_types(n=50):
    """Create OHLCV DataFrame with mixed dtypes including string/bool columns."""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    close_vals = np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0
    df = pd.DataFrame({
        "open": close_vals * 0.99,
        "high": close_vals * 1.01,
        "low": close_vals * 0.98,
        "close": close_vals,
        "volume": np.abs(np.random.randn(n)) * 1e6 + 1e4,
    }, index=dates)
    return df


class TestTypePollutionStringColumns:
    """Verify behavior when OHLCV columns contain string/object dtype."""

    def test_string_in_close_column_raises(self):
        """Expression evaluation should handle string 'close' column gracefully."""
        df = _make_ohlcv_with_types()
        # Inject string values into the close column
        df_with_strings = df.copy()
        df_with_strings["close"] = df_with_strings["close"].astype(str)
        ef = ExpressionFactor(name="t", expression="close + 1")
        # String + 1 should raise TypeError
        with pytest.raises((TypeError, ValueError)):
            ef._evaluate_expression(df_with_strings)

    def test_string_in_volume_column(self):
        """String volume column used in expression produces string result (not numeric).
        This is a known limitation - expression evaluation operates on string arrays.
        """
        df = _make_ohlcv_with_types()
        df_copy = df.copy()
        df_copy["volume"] = df_copy["volume"].astype(str)
        ef = ExpressionFactor(name="t", expression="volume * 2")
        result = ef._evaluate_expression(df_copy)
        assert isinstance(result, pd.Series)
        assert result.dtype == object or 'str' in str(result.dtype)

    def test_mixed_string_numeric_columns(self):
        """Expression using numeric column should work even if other columns are strings."""
        df = _make_ohlcv_with_types()
        df_copy = df.copy()
        df_copy["volume"] = df_copy["volume"].astype(str)
        # 'close' is still numeric, so this should work
        ef = ExpressionFactor(name="t", expression="close + open")
        result = ef._evaluate_expression(df_copy)
        assert isinstance(result, pd.Series)
        assert len(result) == len(df_copy)


class TestTypePollutionBooleanColumns:
    """Verify behavior when columns contain boolean values."""

    def test_boolean_close_column_arithmetic(self):
        """Boolean 'close' column used in arithmetic should not silently work."""
        np.random.seed(42)
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        df = pd.DataFrame({
            "open": [True] * n,
            "high": [True] * n,
            "low": [True] * n,
            "close": [True] * n,
            "volume": [1000.0] * n,
        }, index=dates)
        ef = ExpressionFactor(name="t", expression="close + 1")
        result = ef._evaluate_expression(df)
        # In Python/pandas, True + 1 = 2, so this silently works but produces
        # meaningless financial data. The test documents this silent acceptance.
        assert isinstance(result, pd.Series)
        assert (result == 2.0).all()

    def test_boolean_column_in_comparison(self):
        """Boolean column in comparison expression works (True > False)."""
        np.random.seed(42)
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        df = pd.DataFrame({
            "open": [True, False] * 25,
            "high": [True] * n,
            "low": [True] * n,
            "close": [False, True] * 25,
            "volume": [1000.0] * n,
        }, index=dates)
        ef = ExpressionFactor(name="t", expression="close > open")
        result = ef._evaluate_expression(df)
        assert isinstance(result, pd.Series)
        assert result.sum() == 25  # True > False is True, False > True is False


class TestTypePollutionObjectDtype:
    """Verify behavior with object-dtype columns containing mixed types."""

    def test_object_dtype_with_none_values(self):
        """Column with None values mixed with numbers should handle gracefully."""
        np.random.seed(42)
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        close_vals = list(np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0)
        # Inject None values
        for i in range(0, n, 10):
            close_vals[i] = None
        df = pd.DataFrame({
            "open": close_vals,
            "high": close_vals,
            "low": close_vals,
            "close": close_vals,
            "volume": [1000.0] * n,
        }, index=dates)
        ef = ExpressionFactor(name="t", expression="close + 1")
        result = ef._evaluate_expression(df)
        assert isinstance(result, pd.Series)
        assert result.isna().sum() >= 5  # At least the None positions should be NaN

    def test_object_dtype_with_mixed_types(self):
        """Column with mixed int/float/str types should raise or produce NaN."""
        np.random.seed(42)
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        close_vals = list(np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0)
        close_vals[5] = "N/A"
        close_vals[15] = "--"
        df = pd.DataFrame({
            "open": close_vals,
            "high": close_vals,
            "low": close_vals,
            "close": close_vals,
            "volume": [1000.0] * n,
        }, index=dates, dtype=object)
        df["volume"] = df["volume"].astype(float)
        ef = ExpressionFactor(name="t", expression="close + 1")
        with pytest.raises((TypeError, ValueError)):
            ef._evaluate_expression(df)


# ==============================================================================
# Angle 2: Cache Consistency — stale data, key collisions, mutation
# ==============================================================================


class TestCacheConsistency:
    """Verify cache behavior when underlying data changes or keys collide."""

    def test_cached_df_mutation_affects_subsequent_get(self):
        """BUG: If caller mutates a cached DataFrame, subsequent get() returns mutated data.

        The DataCache stores a reference, not a copy. The cached_fetch decorator
        only copies on *return* to the caller, but the stored value in the cache
        is the original reference. If the caller mutates it before the decorator
        wraps it, or if another path accesses the cache directly, mutation is visible.
        """
        cache = DataCache(max_items=100, ttl_seconds=3600)
        original_df = pd.DataFrame({"close": [10.0, 20.0, 30.0]},
                                    index=pd.date_range("2024-01-01", periods=3))
        cache.put("test_key", original_df)

        # Get the cached value (no copy through direct .get())
        retrieved = cache.get("test_key")
        # Mutate the retrieved DataFrame
        retrieved.iloc[0, 0] = 999.0

        # Next get() should return the mutated value (since it's the same object)
        second_retrieved = cache.get("test_key")
        assert second_retrieved.iloc[0, 0] == 999.0, (
            "BUG: Direct cache.get() returns mutated DataFrame. "
            "DataCache.get() should return .copy() for mutable types."
        )

    def test_cached_fetch_decorator_protects_against_mutation(self):
        """cached_fetch decorator should protect cached DataFrames from caller mutation."""
        cache = DataCache(max_items=100, ttl_seconds=3600)
        call_count = [0]

        def fetch_func(symbol, end_date=None):
            call_count[0] += 1
            return pd.DataFrame({"close": [10.0, 20.0, 30.0]},
                                index=pd.date_range("2024-01-01", periods=3))

        decorated = cached_fetch(fetch_func)

        # First call - fetches and caches
        result1 = decorated("SYM001", end_date="2024-04-01")
        assert call_count[0] == 1

        # Mutate the returned DataFrame
        result1.iloc[0, 0] = 999.0

        # Second call - should return cached (original) value, not mutated
        result2 = decorated("SYM001", end_date="2024-04-01")
        assert call_count[0] == 1, "Should use cache, not re-fetch"
        assert result2.iloc[0, 0] == 10.0, (
            "cached_fetch should return a copy, protecting the cached value"
        )

    def test_cache_key_collision_different_arg_order(self):
        """make_cache_key should produce same key regardless of kwarg order."""
        key1 = make_cache_key("get_stock_daily", "SYM001", end_date="2024-04-01", count=100)
        key2 = make_cache_key("get_stock_daily", "SYM001", count=100, end_date="2024-04-01")
        assert key1 == key2, (
            f"Cache keys should be identical for same args, different kwarg order: "
            f"{key1} vs {key2}"
        )

    def test_cache_key_different_symbols_produce_different_keys(self):
        """Different symbols should produce different cache keys."""
        key_a = make_cache_key("get_stock_daily", "SYM001", end_date="2024-04-01")
        key_b = make_cache_key("get_stock_daily", "SYM002", end_date="2024-04-01")
        assert key_a != key_b

    def test_cache_key_with_dataframe_arg_skips_df_content(self):
        """make_cache_key should include DataFrame content in the key to avoid cache poisoning."""
        df_a = pd.DataFrame({"close": [1.0, 2.0]})
        df_b = pd.DataFrame({"close": [999.0, 999.0]})
        key_a = make_cache_key("some_func", df_a)
        key_b = make_cache_key("some_func", df_b)
        assert key_a != key_b, (
            "Different DataFrames should produce different cache keys to avoid poisoning."
        )

    def test_cache_eviction_oldest_first(self):
        """Cache should evict the oldest item when at capacity."""
        cache = DataCache(max_items=3, ttl_seconds=3600)
        cache.put("a", 1)
        time.sleep(0.01)
        cache.put("b", 2)
        time.sleep(0.01)
        cache.put("c", 3)
        # Cache is full, next put should evict "a" (oldest)
        cache.put("d", 4)
        assert cache.get("a") is None, "Oldest item 'a' should have been evicted"
        assert cache.get("b") == 2
        assert cache.get("c") == 3
        assert cache.get("d") == 4

    def test_cache_ttl_expiration(self):
        """Items should expire after TTL."""
        cache = DataCache(max_items=100, ttl_seconds=0)  # 0 second TTL = instant expiry
        cache.put("key", "value")
        # With 0 TTL, the item should already be expired on next get
        time.sleep(0.01)
        assert cache.get("key") is None

    def test_concurrent_cache_access_no_crash(self):
        """Concurrent cache.get/put should not crash (thread safety test)."""
        cache = DataCache(max_items=1000, ttl_seconds=3600)
        errors = []

        def writer(n):
            try:
                for i in range(50):
                    cache.put(f"key_{n}_{i}", f"value_{n}_{i}")
            except Exception as e:
                errors.append(f"writer_{n}: {e}")

        def reader(n):
            try:
                for i in range(50):
                    cache.get(f"key_{n}_{i}")
            except Exception as e:
                errors.append(f"reader_{n}: {e}")

        threads = []
        for i in range(5):
            threads.append(threading.Thread(target=writer, args=(i,)))
            threads.append(threading.Thread(target=reader, args=(i,)))

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Concurrent cache access errors: {errors}"


# ==============================================================================
# Angle 3: Extreme Value Combinations — overflow, inf, NaN islands
# ==============================================================================


class TestExtremeNumericValues:
    """Verify factor computations with extreme numeric inputs."""

    def test_winsorize_with_all_inf_column(self):
        """winsorize_series on all-inf column should produce all-NaN, not crash."""
        s = pd.Series([np.inf, np.inf, -np.inf, np.inf, -np.inf])
        result = winsorize_series(s, n=3.0)
        assert result.isna().all(), (
            "winsorize on all-inf column should produce all NaN"
        )

    def test_winsorize_with_mixed_extreme_values(self):
        """winsorize_series with 1e308 and 1e-308 values."""
        s = pd.Series([1e308, 1e-308, 1.0, 2.0, 3.0, -1e308])
        result = winsorize_series(s, n=3.0)
        # Should not crash; extreme values should be clipped
        assert not np.isinf(result.dropna()).any(), (
            "winsorize result should not contain inf"
        )

    def test_standardize_with_single_value_among_nans(self):
        """standardize_series with one non-NaN value should not crash or produce inf."""
        s = pd.Series([np.nan, np.nan, 42.0, np.nan, np.nan])
        result = standardize_series(s, winsorize=False, method="zscore")
        # With std=0, zscore should return unchanged (existing behavior)
        assert not np.isinf(result).any(), (
            "standardize should not produce inf with single value"
        )

    def test_standardize_minmax_with_all_same_values(self):
        """minmax standardize with all identical values should return unchanged."""
        s = pd.Series([5.0, 5.0, 5.0, 5.0])
        result = standardize_series(s, winsorize=False, method="minmax")
        assert result.equals(s), (
            "minmax with constant series should return unchanged"
        )

    def test_rolling_mean_of_extreme_values(self):
        """rolling mean of [1e150, 1e-150, 1e150] should not overflow."""
        n = 100
        np.random.seed(42)
        values = np.array([1e150, 1e-150] * 50)
        s = pd.Series(values)
        result = s.rolling(window=10).mean()
        # Should not be inf (1e150 * 5 / 10 is still finite in float64)
        finite_count = result.dropna().apply(lambda x: not np.isinf(x)).sum()
        assert finite_count > 0, "rolling mean of extreme values should have finite results"

    def test_expression_factor_with_inf_in_close(self):
        """ExpressionFactor with inf values in close column."""
        np.random.seed(42)
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        close_vals = np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0
        close_vals[10] = np.inf
        close_vals[20] = -np.inf
        df = pd.DataFrame({
            "open": close_vals * 0.99,
            "high": close_vals * 1.01,
            "low": close_vals * 0.98,
            "close": close_vals,
            "volume": np.abs(np.random.randn(n)) * 1e6 + 1e4,
        }, index=dates)
        ef = ExpressionFactor(name="t", expression="close + 1")
        result = ef._evaluate_expression(df)
        # _evaluate_expression replaces inf with NaN
        assert not np.isinf(result).any(), (
            "ExpressionFactor should replace inf in results with NaN"
        )

    def test_expression_factor_log_of_negative(self):
        """np.log of negative close values should produce NaN, not crash."""
        np.random.seed(42)
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        close_vals = np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0
        # Inject negative values
        close_vals[5] = -10.0
        close_vals[15] = -5.0
        df = pd.DataFrame({
            "open": close_vals * 0.99,
            "high": np.abs(close_vals) * 1.01,
            "low": np.abs(close_vals) * 0.98,
            "close": close_vals,
            "volume": np.abs(np.random.randn(n)) * 1e6 + 1e4,
        }, index=dates)
        ef = ExpressionFactor(name="t", expression="np.log(close)")
        result = ef._evaluate_expression(df)
        assert result.iloc[5] != result.iloc[5]  # NaN check
        assert result.iloc[15] != result.iloc[15]  # NaN check

    def test_expression_factor_sqrt_of_negative(self):
        """np.sqrt of negative values should produce NaN."""
        np.random.seed(42)
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        close_vals = np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0
        close_vals[8] = -100.0
        df = pd.DataFrame({
            "open": close_vals,
            "high": np.abs(close_vals) * 1.01,
            "low": np.abs(close_vals) * 0.98,
            "close": close_vals,
            "volume": np.abs(np.random.randn(n)) * 1e6 + 1e4,
        }, index=dates)
        ef = ExpressionFactor(name="t", expression="np.sqrt(close)")
        result = ef._evaluate_expression(df)
        assert result.iloc[8] != result.iloc[8], (
            "sqrt of negative should be NaN"
        )

    def test_all_nan_dataframe(self):
        """ExpressionFactor on all-NaN DataFrame should return all-NaN Series."""
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        df = pd.DataFrame({
            "open": [np.nan] * n,
            "high": [np.nan] * n,
            "low": [np.nan] * n,
            "close": [np.nan] * n,
            "volume": [np.nan] * n,
        }, index=dates)
        ef = ExpressionFactor(name="t", expression="close + open")
        result = ef._evaluate_expression(df)
        assert result.isna().all(), (
            "Expression on all-NaN data should return all NaN"
        )

    def test_nan_island_in_rolling_computation(self):
        """Rolling computation with NaN surrounded by valid values."""
        np.random.seed(42)
        n = 100
        values = np.random.randn(n)
        values[48:52] = np.nan  # NaN island in the middle
        s = pd.Series(values)
        result = s.rolling(window=10).mean()
        # The NaN island should propagate to nearby rolling windows
        assert result.iloc[48:51].isna().all(), (
            "NaN island should affect rolling mean window"
        )
        # Values before and after should still be computed
        assert not np.isnan(result.iloc[0:40]).all(), (
            "NaN should not break computation before the island"
        )
        assert not np.isnan(result.iloc[60:]).all(), (
            "NaN should not break computation after the island"
        )

    def test_subnormal_float_in_winsorize(self):
        """winsorize_series with subnormal float values (~5e-324)."""
        s = pd.Series([0.0, 1e-323, 1e-320, 1.0, 2.0, 3.0, 1e-308])
        result = winsorize_series(s, n=3.0)
        assert not np.isinf(result).any()

    def test_pow_extreme_exponent(self):
        """np.power(close, 1000) with close > 1 should overflow to inf."""
        np.random.seed(42)
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        close_vals = np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0
        df = pd.DataFrame({
            "open": close_vals,
            "high": close_vals * 1.01,
            "low": close_vals * 0.98,
            "close": close_vals,
            "volume": np.abs(np.random.randn(n)) * 1e6 + 1e4,
        }, index=dates)
        ef = ExpressionFactor(name="t", expression="np.power(close, 1000)")
        result = ef._evaluate_expression(df)
        # close ~10, 10^1000 overflows to inf
        # ExpressionFactor should replace inf with NaN
        assert not np.isinf(result).any(), (
            "pow overflow to inf should be replaced with NaN"
        )


# ==============================================================================
# Cross-cutting: Type pollution + cache + extreme values combined
# ==============================================================================


class TestCombinedEdgeCases:
    """Edge cases that combine multiple problematic inputs."""

    def test_cache_key_with_extreme_values(self):
        """make_cache_key with extreme numeric values in kwargs."""
        key1 = make_cache_key("func", count=100, threshold=1e308)
        key2 = make_cache_key("func", count=100, threshold=1e307)
        assert key1 != key2, (
            "Extreme values should produce different cache keys"
        )

    def test_expression_with_boolean_and_extreme_values(self):
        """Expression with boolean close column and extreme open values."""
        np.random.seed(42)
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        df = pd.DataFrame({
            "open": [1e308] * n,
            "high": [1e308] * n,
            "low": [1e-308] * n,
            "close": [True] * n,
            "volume": [1000.0] * n,
        }, index=dates)
        ef = ExpressionFactor(name="t", expression="close + open")
        # Boolean True + 1e308 = 1e308 (float), should not crash
        result = ef._evaluate_expression(df)
        assert isinstance(result, pd.Series)
        assert (result == 1e308 + 1).all()

    def test_winsorize_then_standardize_extreme_pipeline(self):
        """Pipeline: winsorize -> standardize on extreme values should not produce NaN."""
        s = pd.Series([1e308, -1e308, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        result = winsorize_series(s, n=3.0)
        result = standardize_series(result, winsorize=False, method="zscore")
        # After winsorization, extreme values should be clipped, then standardized
        assert not np.isinf(result).any(), (
            "winsorize -> standardize pipeline should not produce inf"
        )
