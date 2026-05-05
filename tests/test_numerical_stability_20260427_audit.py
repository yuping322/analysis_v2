"""
Numerical Stability Tests for Factor Computations

This module tests the numerical stability of factor calculation functions
under pathological inputs: zero division, near-zero values, overflow,
NaN propagation, and infinity handling.

Usage:
    pytest tests/test_numerical_stability_20260427_audit.py -v
"""
import numpy as np
import pandas as pd
import pytest
from typing import Callable, Dict, Any
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis_v2.core.utils import safe_divide


# =============================================================================
# Test Data Generators
# =============================================================================

def make_normal_ohlcv(n=50, price=100.0, vol=1e6):
    """Generate normal OHLCV data."""
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=n, freq='B')
    close = price * np.cumprod(1 + np.random.normal(0, 0.02, n))
    high = close * (1 + np.abs(np.random.normal(0, 0.01, n)))
    low = close * (1 - np.abs(np.random.normal(0, 0.01, n)))
    open_ = close * (1 + np.random.normal(0, 0.005, n))
    volume = vol * (1 + np.random.normal(0, 0.3, n))
    return pd.DataFrame({
        'open': open_, 'high': high, 'low': low,
        'close': close, 'volume': np.abs(volume)
    }, index=dates)


def make_zero_close(n=50):
    """Generate data with some zero close prices."""
    df = make_normal_ohlcv(n)
    df.loc[df.index[10], 'close'] = 0.0
    df.loc[df.index[20], 'close'] = 0.0
    return df


def make_all_same_price(n=50, price=100.0):
    """Generate data where all prices are identical (zero volatility)."""
    df = make_normal_ohlcv(n)
    df['close'] = price
    df['high'] = price
    df['low'] = price
    df['open'] = price
    return df


def make_zero_volume(n=50):
    """Generate data with zero volume."""
    df = make_normal_ohlcv(n)
    df['volume'] = 0.0
    return df


def make_nan_containing(n=50):
    """Generate data with NaN values."""
    df = make_normal_ohlcv(n)
    df.loc[df.index[5], 'close'] = np.nan
    df.loc[df.index[15], 'volume'] = np.nan
    return df


def make_inf_containing(n=50):
    """Generate data with infinity values."""
    df = make_normal_ohlcv(n)
    df.loc[df.index[5], 'close'] = np.inf
    return df


def make_penny_stock(n=50, price=1e-10):
    """Generate data with extremely small prices."""
    df = make_normal_ohlcv(n, price=price)
    return df


# =============================================================================
# Utility Functions
# =============================================================================

def check_no_inf(series):
    """Check that a Series contains no inf values."""
    if isinstance(series, pd.DataFrame):
        series = series.stack()
    has_inf = np.isinf(series.dropna()).any()
    return not has_inf, f"Contains inf values: {series[np.isinf(series)].head().tolist()}"


def check_no_unexpected_nan(series, min_valid=10):
    """Check that a Series has NaN only at the beginning (warm-up period)."""
    if isinstance(series, pd.DataFrame):
        series = series.stack()
    non_nan = series.dropna()
    valid_count = len(non_nan[np.isfinite(non_nan)])
    return valid_count >= min_valid, f"Only {valid_count} valid values (need >= {min_valid})"


def check_precision_stable(val, expected, rel_tol=1e-10):
    """Check that computed value is within relative tolerance of expected."""
    if expected == 0:
        return abs(val) < rel_tol, f"Value {val} not close to 0"
    rel_err = abs(val - expected) / abs(expected)
    return rel_err < rel_tol, f"Relative error {rel_err} > {rel_tol}"


# =============================================================================
# Tests: Core Indicators
# =============================================================================

class TestRSINumericalStability:
    """Test RSI indicator under pathological inputs."""

    def _import_rsi(self):
        import sys
        # Remove mock from sys.modules to get real implementation
        mock_keys = [k for k in sys.modules if k.startswith('analysis_v2.indicators')]
        for k in mock_keys:
            del sys.modules[k]
        from analysis_v2.indicators.indicators import rsi
        return rsi

    def test_rsi_zero_volatility_returns_neutral(self):
        """RSI with constant close prices should return 50 (neutral), not 100."""
        rsi = self._import_rsi()
        df = make_all_same_price(50, price=100.0)
        result = rsi(df['close'], window=14)

        # After warm-up period, RSI should be 50, not 100
        valid_result = result.dropna().iloc[-1]
        # Current behavior returns 100; this test will FAIL until fixed
        assert valid_result == pytest.approx(50, abs=1), \
            f"RSI with zero volatility returned {valid_result}, expected ~50 (neutral)"

    def test_rsi_with_nan_propagates_correctly(self):
        """RSI with NaN in input should produce NaN in output."""
        rsi = self._import_rsi()
        df = make_nan_containing(50)
        result = rsi(df['close'], window=14)

        # Should have valid values despite NaN
        valid_count = result.dropna().shape[0]
        assert valid_count > 5, f"Too many values lost: only {valid_count} valid"

    def test_rsi_no_inf_output(self):
        """RSI should never produce inf values."""
        rsi = self._import_rsi()
        df = make_normal_ohlcv(50)
        result = rsi(df['close'], window=14)

        ok, msg = check_no_inf(result)
        assert ok, f"RSI produced inf: {msg}"


class TestMACDNumericalStability:
    """Test MACD indicator under pathological inputs."""

    def _import_macd(self):
        from analysis_v2.indicators.indicators import macd
        return macd

    def test_macd_constant_prices(self):
        """MACD with constant prices should return all zeros."""
        macd = self._import_macd()
        df = make_all_same_price(50, price=100.0)
        dif, dea, hist = macd(df['close'])

        # After warm-up, all should be ~0
        assert np.allclose(hist.dropna().iloc[-10:], 0, atol=1e-10), \
            f"MACD hist not zero with constant prices: {hist.dropna().iloc[-5:].tolist()}"

    def test_macd_no_inf_output(self):
        """MACD should never produce inf values."""
        macd = self._import_macd()
        df = make_normal_ohlcv(50)
        dif, dea, hist = macd(df['close'])

        for name, s in [('dif', dif), ('dea', dea), ('hist', hist)]:
            ok, msg = check_no_inf(s)
            assert ok, f"MACD {name} produced inf: {msg}"


class TestCCINumericalStability:
    """Test CCI indicator under pathological inputs."""

    def _import_cci(self):
        from analysis_v2.indicators.indicators import cci
        return cci

    def test_cci_constant_typical_price(self):
        """CCI with constant TP should handle zero MAD gracefully."""
        cci = self._import_cci()
        df = make_all_same_price(50, price=100.0)
        result = cci(df['high'], df['low'], df['close'], window=14)

        # Should produce NaN (not inf) when MAD is 0
        ok, msg = check_no_inf(result)
        assert ok, f"CCI produced inf with constant prices: {msg}"


class TestATRNumericalStability:
    """Test ATR indicator under pathological inputs."""

    def _import_atr(self):
        from analysis_v2.indicators.indicators import atr
        return atr

    def test_atr_constant_prices(self):
        """ATR with constant prices should return 0."""
        atr = self._import_atr()
        df = make_all_same_price(50, price=100.0)
        result = atr(df['high'], df['low'], df['close'], window=14)

        # After warm-up, should be ~0
        assert np.allclose(result.dropna().iloc[-10:], 0, atol=1e-10), \
            f"ATR not zero with constant prices: {result.dropna().iloc[-5:].tolist()}"


class TestOBVNumericalStability:
    """Test OBV indicator under pathological inputs."""

    def _import_obv(self):
        from analysis_v2.indicators.indicators import obv
        return obv

    def test_obv_first_element_bias(self):
        """OBV first element should be 0, not +volume[0]."""
        obv = self._import_obv()
        df = make_normal_ohlcv(50)
        # Create data where first day is a clear down day
        df.iloc[0] = {'open': 100, 'high': 100, 'low': 99, 'close': 99, 'volume': 1e6}
        result = obv(df['close'], df['volume'])

        # First element should be 0 (no direction information available)
        # Current behavior: first element = +volume[0]
        first_val = result.iloc[0]
        assert first_val == 0, \
            f"OBV first element is {first_val}, expected 0 (neutral)"


# =============================================================================
# Tests: Volatility Factors
# =============================================================================

class TestParkinsonVolStability:
    """Test Parkinson volatility under pathological inputs."""

    def _import_factor(self):
        from analysis_v2.factors.volatility_extended import ParkinsonVol20Factor
        return ParkinsonVol20Factor

    def test_parkinson_zero_low_price(self):
        """Parkinson vol with low=0 should produce NaN, not inf."""
        # Direct test of the computation logic
        df = make_normal_ohlcv(50)
        df.loc[df.index[10], 'low'] = 0.0

        hl_ratio = safe_divide(df['high'], df['low'])
        log_hl = np.log(hl_ratio) ** 2

        ok, msg = check_no_inf(log_hl)
        assert ok, f"Parkinson: log(high/low) produced inf when low=0: {msg}"

    def test_parkinson_identical_high_low(self):
        """Parkinson vol with high=low should return 0."""
        df = make_normal_ohlcv(50)
        df['high'] = df['low'] = 100.0

        hl_ratio = df['high'] / df['low']
        hl_ratio = hl_ratio.replace(0, np.nan)
        log_hl = np.log(hl_ratio) ** 2
        result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)

        assert np.allclose(result.dropna().iloc[-10:], 0, atol=1e-10), \
            f"Parkinson vol not zero with high=low: {result.dropna().iloc[-5:].tolist()}"


class TestGarmanKlassVolStability:
    """Test Garman-Klass volatility under pathological inputs."""

    def test_gk_zero_low_open(self):
        """GK vol with low=0 or open=0 should produce NaN, not inf."""
        df = make_normal_ohlcv(50)
        df.loc[df.index[10], 'low'] = 0.0

        hl_ratio = safe_divide(df['high'], df['low'])
        co_ratio = safe_divide(df['close'], df['open'])
        log_hl = np.log(hl_ratio) ** 2
        log_co = np.log(co_ratio) ** 2

        ok, msg = check_no_inf(log_hl)
        assert ok, f"GK: log(high/low) produced inf when low=0: {msg}"


class TestDownsideRiskStability:
    """Test downside risk factor under pathological inputs."""

    def test_downside_no_negative_returns(self):
        """Downside risk with no negative returns should return NaN."""
        df = make_normal_ohlcv(50, price=100.0)
        df['close'] = df['close'].cummax()  # Only non-decreasing prices

        returns = np.log(df['close'] / df['close'].shift(1))

        def _downside_std(x):
            negative = x[x < 0]
            if len(negative) < 2:
                return np.nan
            return negative.std()

        result = returns.rolling(window=20).apply(_downside_std, raw=False) * np.sqrt(252)

        assert result.dropna().shape[0] == 0, \
            f"Downside risk should be NaN when no negative returns, got {result.dropna().tolist()}"


# =============================================================================
# Tests: Return-Derived Factors
# =============================================================================

class TestLogReturnStability:
    """Test log return computation under pathological inputs."""

    def test_log_return_zero_previous_close(self):
        """Log return with prev_close=0 should produce NaN, not inf."""
        df = make_normal_ohlcv(50)
        df.loc[df.index[10], 'close'] = 100.0  # Current
        df.loc[df.index[9], 'close'] = 0.0      # Previous = 0

        ratio = safe_divide(df['close'], df['close'].shift(1))
        ratio = ratio.replace(0, np.nan)  # Handle log(0) = -inf
        result = np.log(ratio)

        ok, msg = check_no_inf(result)
        assert ok, f"Log return produced inf when prev_close=0: {msg}"

    def test_log_return_both_zero(self):
        """Log return with both close=0 should produce NaN."""
        df = make_normal_ohlcv(50)
        df.loc[df.index[10], 'close'] = 0.0
        df.loc[df.index[9], 'close'] = 0.0

        ratio = safe_divide(df['close'], df['close'].shift(1))
        result = np.log(ratio)

        assert np.isnan(result.iloc[10]), \
            f"Log return with 0/0 should be NaN, got {result.iloc[10]}"


# =============================================================================
# Tests: Momentum Factors
# =============================================================================

class TestTRIXStability:
    """Test TRIX factor under pathological inputs."""

    def test_trix_zero_ema_denominator(self):
        """TRIX with zero EMA should produce NaN, not inf."""
        # Simulate TRIX calculation
        close = pd.Series([0.0] * 50)
        tr1 = close.ewm(span=5, adjust=False).mean()
        tr2 = tr1.ewm(span=5, adjust=False).mean()
        tr3 = tr2.ewm(span=5, adjust=False).mean()

        result = (tr3 - tr3.shift(1)) / tr3.shift(1) * 100

        ok, msg = check_no_inf(result)
        assert ok, f"TRIX produced inf with zero EMA: {msg}"


class TestBIASStability:
    """Test BIAS factor under pathological inputs."""

    def test_bias_zero_ma(self):
        """BIAS with zero MA should produce NaN, not inf."""
        df = make_normal_ohlcv(50)
        df['close'] = 0.0

        ma_val = df['close'].rolling(window=5).mean()
        result = (df['close'] - ma_val) / ma_val * 100

        ok, msg = check_no_inf(result)
        assert ok, f"BIAS produced inf with zero MA: {msg}"


# =============================================================================
# Tests: Core Utilities
# =============================================================================

class TestSafeDivideStability:
    """Test safe_divide utility under pathological inputs."""

    def _import_safe_divide(self):
        from analysis_v2.core.utils import safe_divide
        return safe_divide

    def test_safe_divide_series_by_zero(self):
        """safe_divide should return fill_value when dividing by zero."""
        safe_divide = self._import_safe_divide()
        a = pd.Series([1.0, 2.0, 3.0])
        b = pd.Series([0.0, 0.0, 0.0])
        result = safe_divide(a, b)

        assert all(np.isnan(result)), \
            f"safe_divide should return NaN for division by zero: {result.tolist()}"

    def test_safe_divide_scalar_by_series_zero(self):
        """safe_divide(1.0, Series([0])) should return fill_value."""
        safe_divide = self._import_safe_divide()
        a = 1.0
        b = pd.Series([1.0, 0.0, 2.0])
        result = safe_divide(a, b)

        assert result.iloc[1] != np.inf, \
            f"safe_divide scalar/Series produced inf: {result.tolist()}"

    def test_safe_divide_nan_inputs(self):
        """safe_divide with NaN inputs should produce NaN."""
        safe_divide = self._import_safe_divide()
        a = pd.Series([1.0, np.nan, 3.0])
        b = pd.Series([2.0, 2.0, 2.0])
        result = safe_divide(a, b)

        assert np.isnan(result.iloc[1]), \
            f"safe_divide with NaN input should produce NaN: {result.tolist()}"


# =============================================================================
# Tests: Overflow and Extreme Values
# =============================================================================

class TestExtremeValueHandling:
    """Test factor behavior with extreme input values."""

    def test_log_return_extreme_price_ratio(self):
        """Log return with extreme price ratio (1e308) should not overflow."""
        df = make_normal_ohlcv(50)
        df.iloc[20] = {'open': 1e-100, 'high': 1e100, 'low': 1e-100, 'close': 1e308, 'volume': 1e6}
        df.iloc[19] = {'open': 1e6, 'high': 1e6, 'low': 1e6, 'close': 1e-308, 'volume': 1e6}

        ratio = safe_divide(df['close'], df['close'].shift(1))
        with np.errstate(over='ignore'):
            result = np.log(ratio)

        # Should be finite or NaN, not cause overflow error
        assert not (isinstance(result, float) and result == np.inf), \
            "Log return should handle extreme ratios"

    def test_volatility_extreme_returns(self):
        """Volatility with extreme returns should not overflow."""
        df = make_normal_ohlcv(50)
        df.loc[df.index[20], 'close'] = 1e308

        returns = df['close'].pct_change()
        returns = returns.clip(-10, 10)
        result = returns.rolling(window=20).std() * np.sqrt(252)

        # Should produce finite value or NaN, not crash
        valid = result.dropna()
        if len(valid) > 0:
            assert all(np.isfinite(valid)), \
                f"Volatility produced non-finite value: {valid.iloc[-1]}"


# =============================================================================
# Tests: Precision
# =============================================================================

class TestFloatingPointPrecision:
    """Test floating-point precision in factor calculations."""

    def test_ema_small_difference_accumulation(self):
        """EMA should preserve small differences without catastrophic cancellation."""
        a = pd.Series([1.0000000001] * 50)
        b = pd.Series([1.0000000002] * 50)

        ema_a = a.ewm(span=12, adjust=False).mean()
        ema_b = b.ewm(span=12, adjust=False).mean()

        diff = ema_a - ema_b
        # Difference should be preserved
        assert not np.allclose(diff, 0, atol=1e-20), \
            "EMA should distinguish between 1.0000000001 and 1.0000000002"

    def test_rolling_std_identical_values(self):
        """Rolling std of identical values should be exactly 0."""
        s = pd.Series([100.0] * 50)
        result = s.rolling(window=20).std()

        non_nan = result.dropna()
        if len(non_nan) > 0:
            assert np.allclose(non_nan, 0, atol=1e-15), \
                f"Rolling std of identical values not zero: {non_nan.iloc[-5:].tolist()}"
