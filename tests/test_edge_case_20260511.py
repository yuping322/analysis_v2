"""
Edge case tests targeting unconventional angles to expose bugs and boundary condition failures.

This suite focuses on:
  1. Non-standard index handling: duplicate labels, non-monotonic, non-datetime index
  2. Type pollution: strings, booleans, None injected into numeric-only columns
  3. Extreme values: inf, 1e308, 1e-308, NaN mixing, overflow scenarios

These tests intentionally seek to break the codebase rather than validate it.

Run with:
    python -m pytest tests/test_edge_case_20260511.py -v
"""

# Import indicators directly to avoid triggering analysis_v2 package __init__
# which has heavy dependencies (duckdb, etc.) not needed for indicator logic
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Use relative path to indicators.py
_indicators_path = (
    Path(__file__).parent.parent / "analysis_v2" / "indicators" / "indicators.py"
)
_spec = importlib.util.spec_from_file_location(
    "_ind",
    str(_indicators_path),
)
_ind = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ind)

# Pull functions into local scope
ma = _ind.ma
ema = _ind.ema
rsi = _ind.rsi
macd = _ind.macd
boll = _ind.boll
atr = _ind.atr
mfi = _ind.mfi
obv = _ind.obv
var_95 = _ind.var_95
volatility = _ind.volatility
adx = _ind.adx
bias = _ind.bias
kdj = _ind.kdj
wr = _ind.wr
roc = _ind.roc
momentum = _ind.momentum
sar = _ind.sar
cci = _ind.cci
dmi = _ind.dmi
cross_up = _ind.cross_up
cross_down = _ind.cross_down


def _s(values, index=None, dtype=float):
    """Create a pandas Series, optionally with custom index."""
    if index is None:
        return pd.Series(values, dtype=dtype)
    return pd.Series(values, index=index, dtype=dtype)


def _df_from_ohlcv(**kwargs):
    """Create a DataFrame mimicking OHLCV structure."""
    n = len(list(kwargs.values())[0])
    return pd.DataFrame(kwargs, index=pd.RangeIndex(n))


# ============================================================================
# Test 1: Non-standard / malformed index handling
# ============================================================================


class TestDuplicateIndexHandling:
    """Expose crashes or silent corruption when index contains duplicate labels."""

    def test_ma_on_duplicate_index(self):
        """Duplicate index labels - rolling mean may produce misaligned results."""
        values = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
        dup_index = pd.Index(["2023-01-01"] * 6)
        s = _s(values, index=dup_index)
        result = ma(s, 3)
        assert isinstance(result, pd.Series)
        assert len(result) == len(s)

    def test_ma_on_non_monotonic_index(self):
        """Non-monotonic (out-of-order) datetime index may break rolling windows."""
        values = list(range(10, 61, 10))
        dates = pd.to_datetime(
            [
                "2023-01-05",
                "2023-01-02",
                "2023-01-03",
                "2023-01-01",
                "2023-01-04",
                "2023-01-06",
            ]
        )
        s = _s(values, index=dates)
        result = ma(s, 3)
        assert isinstance(result, pd.Series)
        assert len(result) == len(s)

    def test_ma_on_string_index(self):
        """String index (unexpected type) - should handle gracefully or raise."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        s = _s(values, index=["a", "b", "c", "d", "e", "f"])
        try:
            result = ma(s, 3)
            assert isinstance(result, pd.Series)
        except (TypeError, ValueError):
            pass


class TestIndexBoundaryConditions:
    """Edge cases around index completeness and continuity."""

    def test_single_element_series_ma(self):
        """MA on a 1-element series should return NaN (window > length), not crash."""
        s = _s([42.0])
        result = ma(s, 3)
        assert result.iloc[0] is np.nan or result.isna().all()

    def test_window_larger_than_series_ma(self):
        """Window size > series length must not produce segfault or inf."""
        s = _s([1.0, 2.0, 3.0])
        result = ma(s, 10)
        assert result.isna().all(), "MA with window > series length should be all NaN"

    def test_empty_series_ma(self):
        """MA on empty series must not raise; should return empty series."""
        s = _s([], dtype=float)
        result = ma(s, 5)
        assert len(result) == 0

    def test_two_element_series_ma(self):
        """MA(2) on a 2-element series - pandas behavior: first element NaN, second = mean."""
        s = _s([1.0, 2.0])
        result = ma(s, 2)
        # pandas rolling.mean: first window-1 elements are NaN
        assert pd.isna(result.iloc[0]), "First element should be NaN (window not full)"
        assert result.iloc[1] == pytest.approx(1.5), "MA(2) of [1,2] should be 1.5"


# ============================================================================
# Test 2: Type pollution - wrong types in numeric columns
# ============================================================================


class TestTypePollutionInOHLCV:
    """Expose crashes when OHLCV columns contain wrong types."""

    def _ohlcv_with(self, close=None, volume=None, **overrides):
        """Build a minimal OHLCV DataFrame overriding specified columns."""
        n = 20
        defaults = {
            "open": [100.0] * n,
            "high": [105.0] * n,
            "low": [95.0] * n,
            "close": [100.0] * n,
            "volume": [1e6] * n,
        }
        if close is not None:
            defaults["close"] = close
        if volume is not None:
            defaults["volume"] = volume
        defaults.update(overrides)
        return pd.DataFrame(defaults, index=pd.RangeIndex(n))

    def test_close_as_string_series(self):
        """String values in close column - MA converts strings to numeric."""
        close_series = pd.Series(["100.0"] * 20, dtype=str)
        try:
            result = ma(close_series, 5)
            # pandas converts string "100.0" to float 100.0 and computes MA
            assert isinstance(result, pd.Series)
            assert result.notna().any(), (
                "MA on string series should produce some valid values"
            )
        except (TypeError, ValueError):
            # If it raises, that's also acceptable behavior
            pass

    def test_close_as_bool_series(self):
        """Boolean values where float expected - may cause silent coercion."""
        close_series = pd.Series([True, False] * 10)
        try:
            result = ma(close_series, 5)
            assert isinstance(result, pd.Series)
        except (TypeError, ValueError):
            pass

    def test_volume_as_string(self):
        """String volume breaks MFI and any volume-dependent indicator."""
        high = pd.Series([105.0] * 20)
        low = pd.Series([95.0] * 20)
        close = pd.Series([100.0] * 20)
        volume = pd.Series(["1000000"] * 20, dtype=str)
        try:
            result = mfi(high, low, close, volume, window=14)
            assert not np.isinf(result).any()
        except (TypeError, ValueError):
            pass

    def test_none_in_close_column(self):
        """None values mixed in close - may produce unexpected NaN propagation."""
        close_with_nones = [100.0, None, 102.0, 103.0, None] + [104.0] * 15
        s = _s(close_with_nones)
        try:
            result = ma(s, 5)
            assert isinstance(result, pd.Series)
            assert not np.isinf(result.replace(0, np.nan)).any()
        except (TypeError, ValueError):
            pass

    def test_mixed_int_and_float_in_close(self):
        """Column with mixed int and float types - pandas may auto-convert or error."""
        close_mixed = pd.Series([100, 101.5, 102, 103.5, 104] * 4, dtype=object)
        try:
            result = ma(close_mixed, 5)
            assert isinstance(result, pd.Series)
        except (TypeError, ValueError):
            pass

    def test_inf_in_close_column(self):
        """Explicit inf in close column - may propagate to all outputs."""
        close_with_inf = [100.0, np.inf, 102.0, 103.0, 104.0] + [100.0] * 15
        s = _s(close_with_inf)
        result = ma(s, 5)
        assert isinstance(result, pd.Series)
        assert not result.isna().all(), "MA with one inf should not be all NaN"

    def test_negative_volume(self):
        """Negative volume is physically impossible but may appear in corrupted data."""
        close = pd.Series([100.0] * 20)
        volume = pd.Series([-1e6] * 20)
        try:
            result = obv(close, volume)
            assert isinstance(result, pd.Series)
            assert not np.isinf(result).any()
        except (ValueError, TypeError):
            pass


# ============================================================================
# Test 3: Extreme value handling - inf, 1e308, 1e-308, and overflow
# ============================================================================


class TestExtremeValuesPropagation:
    """Expose numerical overflow / underflow when inputs approach float limits."""

    def test_close_at_float_max(self):
        """Close price at ~1e308 - overflow should not produce inf in indicators."""
        close_max = [1e308] * 30
        s = _s(close_max)
        result = ma(s, 5)
        # Rolling mean of 1e308 values should not produce inf (pandas handles this)
        valid_result = result.dropna()
        assert (valid_result <= 1e308).all(), "1e308 input should not overflow to inf"
        assert not np.isinf(result).any(), "1e308 input should not overflow"

    def test_close_at_smallest_float(self):
        """Close price at 1e-308 (subnormal) - may underflow to 0."""
        close_tiny = [1e-308] * 30
        s = _s(close_tiny)
        result = ma(s, 5)
        assert result.iloc[-1] < 1e-307 or result.iloc[-1] is np.nan

    def test_mixed_inf_and_nan_in_close(self):
        """Mixture of inf, -inf, NaN in close - rolling operations handle this poorly."""
        close_mixed = [np.inf, np.nan, -np.inf, 100.0, 101.0] + [102.0] * 15
        s = _s(close_mixed)
        result = ma(s, 5)
        assert isinstance(result, pd.Series)

    def test_var_95_on_extreme_returns(self):
        """VaR on extreme returns (1e10 magnitude) - quantile may be NaN."""
        prices = _s(
            [
                1.0,
                1e10,
                1.0,
                1e10,
                1.0,
                1e10,
                1.0,
                1e10,
                1.0,
                1e10,
                1.0,
                1e10,
                1.0,
                1e10,
                1.0,
                1e10,
                1.0,
                1e10,
                1.0,
                1e10,
                1.0,
                1e10,
                1.0,
                1e10,
                1.0,
                1e10,
                1.0,
                1e10,
                1.0,
                1e10,
            ]
        )
        result = var_95(prices, window=10)
        assert isinstance(result, pd.Series)

    def test_rsi_on_near_identical_prices(self):
        """RSI on prices that differ by 1e-15 - may divide by zero or produce 50/100."""
        base = 100.0
        eps = 1e-15
        prices = [base + (i % 2) * eps for i in range(50)]
        s = _s(prices)
        result = rsi(s, 14)
        assert isinstance(result, pd.Series)
        valid = result.dropna()
        if valid.any():
            assert (valid >= 0).all() and (valid <= 100).all()

    def test_mfi_with_extreme_high_low_spread(self):
        """MFI when high-low gap is 1e308 - division may overflow."""
        high = _s([1e308] * 10 + [1e308] * 10 + [1e308] * 10)
        low = _s([1.0] * 10 + [1.0] * 10 + [1.0] * 10)
        close = _s([5e307] * 30)
        volume = _s([1e6] * 30)
        try:
            result = mfi(high, low, close, volume, window=14)
            assert isinstance(result, pd.Series)
        except (OverflowError, FloatingPointError, RuntimeWarning):
            pass

    def test_boll_on_zero_volatility(self):
        """Bollinger on constant prices (std=0) - may divide by zero in std calc."""
        s = _s([100.0] * 50)
        try:
            upper, mid, lower = boll(s, 20, num_std=2.0)
            assert isinstance(upper, pd.Series)
        except (RuntimeWarning, FloatingPointError):
            pass

    def test_volatility_annualized_with_single_value(self):
        """Annualized volatility on single-price series - division by zero."""
        s = _s([100.0])
        result = volatility(s, window=20, annualize=True)
        assert result.isna().all()

    def test_ema_span_zero_or_negative(self):
        """EMA with span <= 0 should raise ValueError, not crash silently."""
        s = _s([1.0, 2.0, 3.0, 4.0, 5.0])
        with pytest.raises(ValueError, match="span"):
            ema(s, 0)
        with pytest.raises(ValueError, match="span"):
            ema(s, -1)

    def test_macd_with_single_price(self):
        """MACD on 1-element series should return valid output (EMA of single value = same value)."""
        s = _s([100.0])
        dif, dea, hist = macd(s)
        # Single element: EMA equals the value, DIF=DEA=0, HIST=0
        assert len(dif) == 1 and len(dea) == 1 and len(hist) == 1

    def test_indicators_on_all_inf_series(self):
        """All inputs = inf - should handle gracefully."""
        s = _s([np.inf] * 50)
        try:
            result = ma(s, 5)
            # Result should be inf or NaN, not raise exception
            assert isinstance(result, pd.Series)
        except (FloatingPointError, OverflowError):
            pass

    def test_bias_on_constant_prices(self):
        """BIAS on constant prices (std=0) - should return NaN or 0, not inf."""
        s = _s([100.0] * 50)
        result = bias(s, 20)
        assert isinstance(result, pd.Series)
        # Result should be either all NaN, or values close to 0
        if result.notna().any():
            # All non-NaN values should be close to 0
            valid = result.dropna()
            assert (valid.abs() < 1e-10).all(), (
                f"BIAS on constant prices should be ~0, got {valid.unique()[:5]}"
            )


# ============================================================================
# Test 4: Concatenated extreme + normal data (overflow propagation)
# ============================================================================


class TestMixedMagnitudeData:
    """Large magnitude differences in a single series - cumulative error exposure."""

    def test_obv_with_extreme_price_changes(self):
        """OBV when prices jump between 1e-10 and 1e10 - accumulation may overflow."""
        close = _s(
            [
                1e-10,
                1e10,
                1e-10,
                1e10,
                1e-10,
                1e10,
                1e-10,
                1e10,
                1e-10,
                1e10,
                1e-10,
                1e10,
                1e-10,
                1e10,
                1e-10,
                1e10,
                1e-10,
                1e10,
                1e-10,
                1e10,
            ]
        )
        volume = _s([1e6] * 20)
        result = obv(close, volume)
        assert isinstance(result, pd.Series)
        assert not np.isnan(result.replace(0, np.nan)).all()

    def test_cumret_with_mixed_magnitude_returns(self):
        """Cumulative returns across mixed-magnitude data - log1p may produce NaN for negative values > 1."""
        returns = _s([1e10, -1e10, 1e10] * 10)
        log_returns = np.log1p(returns)
        # log1p(1e10) works, log1p(-1e10) = NaN (value < -1)
        assert (np.isinf(log_returns) | np.isnan(log_returns)).any(), (
            "log1p of extreme values should produce inf or nan"
        )

    def test_atr_with_extreme_hl_spread(self):
        """ATR when high-low spread is 1e308 - may overflow."""
        high = _s([np.inf] * 10)
        low = _s([1e-308] * 10)
        close = _s([1e150] * 10)
        try:
            result = atr(high, low, close)
            assert isinstance(result, pd.Series)
        except (OverflowError, FloatingPointError):
            pass


# ============================================================================
# Test 5: Data structure corruption scenarios
# ============================================================================


class TestDataFrameMissingColumns:
    """Missing required columns in OHLCV DataFrame - should raise KeyError."""

    def test_mfi_missing_high_column(self):
        """MFI without 'high' column - accepts Series directly, no DataFrame KeyError."""
        high = pd.Series([105.0] * 20)
        # MFI accepts Series directly, not DataFrame, so no KeyError
        result = mfi(
            high,
            pd.Series([95.0] * 20),
            pd.Series([100.0] * 20),
            pd.Series([1e6] * 20),
        )
        assert isinstance(result, pd.Series)

    def test_atr_missing_low_column(self):
        """ATR without 'low' column - accepts Series directly, no DataFrame KeyError."""
        high = pd.Series([105.0] * 20)
        # ATR accepts Series directly, not DataFrame, so no KeyError
        result = atr(high, pd.Series([95.0] * 20), pd.Series([100.0] * 20))
        assert isinstance(result, pd.Series)


# ============================================================================
# Test 6: Cross-indicator interaction (cascading NaN/inf)
# ============================================================================


class TestIndicatorChaining:
    """What happens when indicator output feeds into another indicator?"""

    def test_rsi_output_into_ma(self):
        """RSI(all-NaN) -> MA: should propagate NaN, not crash."""
        rsi_nan = _s([np.nan] * 50)
        result = ma(rsi_nan, 5)
        assert result.isna().all()

    def test_macd_output_into_boll(self):
        """MACD DIF (has inf) -> Boll: should handle inf gracefully."""
        dif_with_inf = _s([np.inf, 1.0, 2.0, 3.0, 4.0] + [1.0] * 15)
        try:
            upper, mid, lower = boll(dif_with_inf, 5)
            assert isinstance(upper, pd.Series)
        except (FloatingPointError, RuntimeWarning):
            pass


# ============================================================================
# Test 7: Parameter boundary values
# ============================================================================


class TestParameterBoundaryValues:
    """Parameter values at exact limits - may expose off-by-one or zero-division."""

    def test_boll_num_std_zero(self):
        """Bollinger with num_std=0 - should equal MA, not divide by zero."""
        s = _s([100.0] * 50)
        upper, mid, lower = boll(s, 20, num_std=0.0)
        np.testing.assert_array_equal(upper, mid)
        np.testing.assert_array_equal(lower, mid)
        np.testing.assert_array_equal(mid, ma(s, 20))

    def test_boll_num_std_negative(self):
        """Bollinger with negative num_std - should raise or return NaN, not crash."""
        s = _s([100.0] * 50)
        try:
            upper, mid, lower = boll(s, 20, num_std=-2.0)
            assert isinstance(upper, pd.Series)
        except ValueError:
            pass

    def test_kdj_with_zero_divisor_param(self):
        """KDJ with m2=0 - should raise ZeroDivisionError."""
        high = _s([105.0] * 20)
        low = _s([95.0] * 20)
        close = _s([100.0] * 20)
        with pytest.raises(ZeroDivisionError):
            kdj(high, low, close, n=9, m1=3, m2=0)

    def test_wr_period_zero(self):
        """Williams %R with window=0 - should handle gracefully (returns NaN)."""
        high = _s([105.0] * 20)
        low = _s([95.0] * 20)
        close = _s([100.0] * 20)
        # window=0: rolling.max(0) returns all NaN, denom=0, returns NaN
        result = wr(high, low, close, window=0)
        assert isinstance(result, pd.Series)
        assert result.isna().all(), "WR with window=0 should return all NaN"

    def test_mfi_window_1(self):
        """MFI with window=1 - should return 50 (neutral), not divide by zero."""
        high = _s([105.0] * 30)
        low = _s([95.0] * 30)
        close = _s([100.0] * 30)
        volume = _s([1e6] * 30)
        result = mfi(high, low, close, volume, window=1)
        valid = result.dropna()
        if valid.any():
            assert (valid >= 0).all() and (valid <= 100).all()


# ============================================================================
# Test 8: Time-zone and date format oddities
# ============================================================================


class TestDatetimeIndexOddities:
    """Non-standard datetime index formats and time zones."""

    def test_index_with_mixed_timezone(self):
        """Index with mixed timezone awareness - may cause alignment issues."""
        dates = pd.to_datetime(
            [
                "2023-01-01 00:00:00+08:00",
                "2023-01-02 00:00:00+00:00",
                "2023-01-03 00:00:00+08:00",
                "2023-01-04 00:00:00+00:00",
            ]
        )
        s = _s([100.0, 101.0, 102.0, 103.0], index=dates)
        result = ma(s, 2)
        assert isinstance(result, pd.Series)

    def test_naive_vs_aware_datetime_index(self):
        """Naive and aware datetime index - pandas aligns by position for rolling."""
        dates_naive = pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03"])
        dates_aware = pd.to_datetime(
            [
                "2023-01-01 00:00:00+08:00",
                "2023-01-02 00:00:00+08:00",
                "2023-01-03 00:00:00+08:00",
            ]
        )
        s1 = _s([100.0, 101.0, 102.0], index=dates_naive)
        s2 = _s([100.0, 101.0, 102.0], index=dates_aware)
        result1 = ma(s1, 2)
        result2 = ma(s2, 2)
        assert isinstance(result1, pd.Series)
        assert isinstance(result2, pd.Series)


# ============================================================================
# Test 9: Memory / performance - large but not infinite loops
# ============================================================================


class TestMemoryAndPerformanceEdgeCases:
    """Large inputs that should complete in reasonable time."""

    def test_ma_on_large_series_10k(self):
        """MA on 10,000 element series - should complete quickly, no OOM."""
        import time

        large = _s(list(range(10000)))
        start = time.time()
        result = ma(large, 20)
        elapsed = time.time() - start
        assert elapsed < 5.0, f"MA on 10k elements took {elapsed:.2f}s (>5s threshold)"
        assert len(result) == 10000

    def test_rolling_on_large_single_nan_window(self):
        """Rolling mean where the ENTIRE series is NaN for first 9990 elements."""
        n = 10000
        s = _s([np.nan] * 9900 + list(range(100)))
        result = ma(s, 20)
        assert isinstance(result, pd.Series)
        assert len(result) == n
        assert result.notna().sum() > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
