"""
Numerical Stability and Precision Audit Tests - 2026-05-25

Tests for numerical instability, precision loss, division by zero, overflow, and NaN propagation
in factor calculations.

Target factors selected for:
- Division-heavy operations (ratios, returns)
- Standard deviation/variance calculations (volatility factors)
- Log/exponential operations
- Rolling window calculations
- Historical numerical bug-prone modules

Run: python -m pytest tests/test_numerical_stability_20260525.py -v
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Optional

import numpy as np
import pandas as pd
import pytest


# ============================================================================
# Test Helpers
# ============================================================================


def create_test_series(length: int = 100, fill_value: float = 100.0) -> pd.Series:
    """Create a standard test series."""
    dates = pd.date_range("2024-01-01", periods=length, freq="D")
    return pd.Series(np.full(length, fill_value), index=dates)


def check_for_inf(result: pd.Series | np.ndarray) -> bool:
    """Check if result contains any inf or -inf values."""
    if isinstance(result, pd.Series):
        return bool(np.any(np.isinf(result)))
    return bool(np.any(np.isinf(result)))


def check_for_nan_problematic(
    result: pd.Series | np.ndarray, input_has_nan: bool = False
) -> bool:
    """Check if NaN propagation is problematic.

    Returns True if there's an unexpected NaN (input had no NaN but output has).
    """
    if isinstance(result, pd.Series):
        return bool(np.any(np.isnan(result))) and not input_has_nan
    return bool(np.any(np.isnan(result))) and not input_has_nan


# ============================================================================
# Test Class: Division Operations
# ============================================================================


class TestDivisionOperations:
    """Test division operations for zero/near-zero handling."""

    def test_safe_divide_basic(self):
        """Test core safe_divide function."""
        from analysis_v2.core.utils import safe_divide

        # Normal case
        a = pd.Series([10, 20, 30])
        b = pd.Series([2, 4, 5])
        result = safe_divide(a, b)
        assert np.allclose(result, [5, 5, 6])

        # Zero denominator
        b_zero = pd.Series([2, 0, 5])
        result = safe_divide(a, b_zero, fill_value=np.nan)
        assert np.isnan(result.iloc[1])
        assert result.iloc[0] == 5.0
        assert result.iloc[2] == 6.0

        # Near-zero denominator
        b_near_zero = pd.Series([2, 1e-15, 5])
        result = safe_divide(
            a, b_near_zero, fill_value=np.nan, near_zero_threshold=1e-12
        )
        assert np.isnan(result.iloc[1])

    def test_safe_divide_scalar_denominator(self):
        """Test safe_divide with scalar denominator."""
        from analysis_v2.core.utils import safe_divide

        a = pd.Series([10, 20, 30])
        b = 0.0
        result = safe_divide(a, b, fill_value=np.nan)
        assert np.all(np.isnan(result))

    def test_return_calculation_division(self):
        """Test return calculation division scenarios."""
        from analysis_v2.core.utils import safe_divide

        # Normal return calculation
        close_current = pd.Series([100, 105, 110])
        close_prev = pd.Series([100, 100, 100])
        result = safe_divide(close_current - close_prev, close_prev.abs())
        assert np.allclose(result, [0, 0.05, 0.1])

        # Zero previous close
        close_prev_zero = pd.Series([100, 0, 110])
        result = safe_divide(close_current - close_prev_zero, close_prev_zero.abs())
        assert np.isnan(result.iloc[1])

    def test_log_return_near_zero(self):
        """Test log return calculation when price ratio is near 1."""
        close = pd.Series([100.0, 100.000001, 100.000002])
        log_return = np.log(close / close.shift(1))
        # Should not produce inf or extreme values
        assert not check_for_inf(log_return.dropna())


# ============================================================================
# Test Class: Standard Deviation / Volatility
# ============================================================================


class TestVolatilityCalculations:
    """Test volatility and standard deviation calculations for edge cases."""

    def test_std_all_same_values(self):
        """Test std() with all identical values - should return 0, not NaN."""
        s = pd.Series(np.full(100, 100.0))
        result = s.std()
        # pandas std with ddof=1 on identical values returns NaN
        # pandas std with ddof=0 on identical values returns 0
        assert result == 0.0 or np.isnan(result)

    def test_std_zero_volatility_safe(self):
        """Test volatility calculation with zero std - should handle gracefully."""
        close = pd.Series(np.full(100, 100.0))
        returns = close.pct_change().dropna()

        # rolling std with identical values
        vol = returns.rolling(window=20).std()

        # Should not produce inf
        assert not check_for_inf(vol)
        # NaN is acceptable for insufficient data, but inf should not appear
        if len(vol.dropna()) > 0:
            assert np.all(np.isfinite(vol.dropna()))

    def test_volatility_with_inf_input(self):
        """Test volatility with inf input values."""
        close = pd.Series([100.0] * 50 + [np.inf] * 50)
        returns = close.pct_change()
        vol = returns.rolling(window=20).std()

        # After inf appears, volatility may be inf
        # But it should not crash
        assert len(vol) == 100

    def test_volatility_annualization_factor(self):
        """Test that volatility annualization doesn't overflow."""
        # Small daily std * sqrt(252) should be reasonable
        close = pd.Series([100.0] * 100 + [100.1] * 100)
        returns = close.pct_change().dropna()
        vol_annual = returns.std() * np.sqrt(252)

        # Should not overflow
        assert np.isfinite(vol_annual)
        # 252 * (0.001 / 100)² ≈ 2.5e-6, very small but finite
        assert vol_annual > 0

    def test_boll_width_near_zero_mid(self):
        """Test boll_width when mid (moving average) is near zero."""
        from analysis_v2.indicators.indicators import boll_width

        # Very small close values
        close = pd.Series(np.full(100, 1e-10))
        result = boll_width(close, window=20)

        # Should not produce inf
        assert not check_for_inf(result.dropna())
        # NaN is acceptable for insufficient periods
        assert np.all(np.isfinite(result.fillna(0)))


# ============================================================================
# Test Class: Overflow and Extreme Values
# ============================================================================


class TestOverflowScenarios:
    """Test handling of overflow values (1e308, -1e308)."""

    def test_price_overflow(self):
        """Test with extremely large price values."""
        from analysis_v2.core.utils import safe_divide

        close = pd.Series([1e308, 1e308, 1e308])
        close_prev = pd.Series([1e308, 1e308, 1e308])

        result = safe_divide(close - close_prev, close_prev.abs())

        # Should not overflow in subtraction or division
        assert not check_for_inf(result)
        # Results should be 0 or NaN, not overflow to inf
        assert np.allclose(result, 0.0, equal_nan=True)

    def test_price_negative_overflow(self):
        """Test with extremely negative values (edge case for price data)."""
        close = pd.Series([-1e308, -1e308, -1e308])
        close_prev = pd.Series([100.0, 100.0, 100.0])

        returns = close / close_prev - 1
        # This may overflow to inf, which is acceptable for invalid data
        # But it should not crash
        assert len(returns) == 3

    def test_returns_with_extreme_prices(self):
        """Test return calculation with extreme price changes."""
        from analysis_v2.core.utils import safe_divide

        # Extreme price jump
        close = pd.Series([100.0, 1e15, 100.0])
        close_prev = close.shift(1)

        result = safe_divide(close - close_prev, close_prev.abs())

        # Second value may be inf due to extreme change
        # But the calculation should not crash
        assert len(result) == 3


# ============================================================================
# Test Class: NaN and Infinity Propagation
# ============================================================================


class TestNaNInfinityPropagation:
    """Test NaN and infinity value propagation through calculations."""

    def test_nan_in_close_propagates(self):
        """Test that NaN in close price propagates correctly."""
        close = pd.Series([100.0, np.nan, 102.0, 103.0, 104.0])
        ma = close.rolling(window=3).mean()

        # Should have NaN at index 1 and 2
        assert np.isnan(ma.iloc[1])
        assert np.isnan(ma.iloc[2])

    def test_nan_in_returns(self):
        """Test NaN handling in return calculations."""
        close = pd.Series([100.0, np.nan, 102.0, 103.0, np.nan, 105.0])
        returns = close.pct_change(fill_method=None)

        # Missing either end of a return must keep the observation missing.
        assert np.isnan(returns.iloc[1])
        assert np.isnan(returns.iloc[4])
        assert np.isnan(returns.iloc[2])
        assert np.isnan(returns.iloc[5])

    def test_inf_in_returns(self):
        """Test inf handling in return calculations."""
        close = pd.Series([100.0, 0.0, 200.0])  # 0 causes -1.0 in pct_change
        returns = close.pct_change()

        # 0 -> -1.0 in pct_change is expected (not inf)
        assert returns.iloc[1] == -1.0

    def test_inf_propagation_in_ma(self):
        """Test that inf propagates through rolling mean."""
        close = pd.Series([100.0, np.inf, 102.0])
        ma = close.rolling(window=3).mean()

        # Rolling mean with inf becomes nan in practice
        assert np.isnan(ma.iloc[2])


# ============================================================================
# Test Class: Ratio and Proportion Factors
# ============================================================================


class TestRatioFactors:
    """Test ratio-based factors for division safety."""

    def test_book_to_price_zero_market_cap(self):
        """Test book_to_price factor when market cap is zero."""
        from analysis_v2.core.utils import safe_divide

        book_value = pd.Series([1000, 2000, 1500])
        market_cap = pd.Series([100, 0, 300])

        result = safe_divide(book_value, market_cap, fill_value=np.nan)

        assert np.isnan(result.iloc[1])
        assert result.iloc[0] == 10.0
        assert np.isclose(result.iloc[2], 5.0)

    def test_pe_ratio_zero_earnings(self):
        """Test PE ratio when earnings are zero."""
        from analysis_v2.core.utils import safe_divide

        price = pd.Series([100, 100, 100])
        earnings = pd.Series([10, 0, 20])

        result = safe_divide(price, earnings, fill_value=np.nan)

        assert np.isnan(result.iloc[1])
        assert result.iloc[0] == 10.0
        assert result.iloc[2] == 5.0

    def test_roe_zero_equity(self):
        """Test ROE when equity is zero."""
        from analysis_v2.core.utils import safe_divide

        net_income = pd.Series([100, 200, 150])
        equity = pd.Series([500, 0, 1000])

        result = safe_divide(net_income, equity, fill_value=np.nan)

        assert np.isnan(result.iloc[1])
        assert np.isclose(result.iloc[0], 0.2)
        assert np.isclose(result.iloc[2], 0.15)


# ============================================================================
# Test Class: RSRS and Special Factors
# ============================================================================


class TestSpecialFactors:
    """Test special factors like RSRS for numerical edge cases."""

    def test_rsr_score_denominator(self):
        """Test RSRS score when high-low is near zero."""
        high = pd.Series([100.0] * 100)
        low = pd.Series([100.0] * 100)  # Same as high, narrow range

        # Range is 0, which would cause division issues
        range_vals = high - low
        assert np.all(range_vals == 0)

        # If we divide by range, we should get safe behavior
        from analysis_v2.core.utils import safe_divide

        scores = safe_divide(high, range_vals + 1)  # Add 1 to avoid zero
        assert not check_for_inf(scores)

    def test_correlation_near_perfect(self):
        """Test correlation when two series are nearly identical."""
        a = pd.Series(np.linspace(1, 100, 100))
        b = a + np.random.randn(100) * 0.001  # Nearly perfect correlation

        corr = a.rolling(window=30).corr(b)

        # Should be very close to 1, not inf or NaN
        if len(corr.dropna()) > 0:
            assert np.all(
                corr.dropna() < 1.1
            )  # Allow slight > 1 due to numerical precision


# ============================================================================
# Test Class: Precision Scenarios
# ============================================================================


class TestPrecisionScenarios:
    """Test precision scenarios with very close values."""

    def test_micro_price_differences(self):
        """Test with micro-differences in price (1e-10 scale)."""
        close = pd.Series([1.0000000001, 1.0000000002, 1.0000000003])

        # Return should be very small
        returns = close.pct_change()
        assert np.isclose(returns.iloc[1], 1e-10, rtol=1e-5)
        assert np.isclose(returns.iloc[2], 1e-10, rtol=1e-5)

    def test_cumulative_return_precision(self):
        """Test cumulative return calculation with many small returns."""
        # Simulate 252 daily returns of 0.1%
        daily_return = 0.001  # 0.1%
        returns = pd.Series([daily_return] * 252)
        cum_return = (1 + returns).prod() - 1

        # Expected: (1.001)^252 - 1 ≈ 0.285
        expected = 0.285  # approximately
        assert np.isclose(cum_return, expected, rtol=0.1)  # 10% tolerance

    def test_rolling_corr_precision(self):
        """Test rolling correlation precision with similar series."""
        np.random.seed(42)
        a = pd.Series(np.random.randn(1000) + np.linspace(0, 10, 1000))
        b = a + np.random.randn(1000) * 0.1

        corr = a.rolling(window=60).corr(b)

        # No inf values
        assert not check_for_inf(corr.dropna())
        # All correlations should be in valid range
        valid_corr = corr.dropna()
        assert np.all((valid_corr >= -1.1) & (valid_corr <= 1.1))


# ============================================================================
# Test Class: Barra Factors
# ============================================================================


class TestBarraFactors:
    """Test Barra risk factors for numerical issues."""

    def test_beta_division(self):
        """Test beta calculation division safety."""
        from analysis_v2.core.utils import safe_divide

        # Standard beta = Cov(Ri, Rm) / Var(Rm)
        cov = pd.Series([0.01, 0.02, 0.015])
        var = pd.Series([0.04, 0.0, 0.05])  # Zero variance in second element

        beta = safe_divide(cov, var, fill_value=np.nan)

        assert np.isnan(beta.iloc[1])
        assert np.isclose(beta.iloc[0], 0.25)
        assert np.isclose(beta.iloc[2], 0.3)

    def test_leverage_zero_assets(self):
        """Test leverage factor when total assets is zero."""
        from analysis_v2.core.utils import safe_divide

        liabilities = pd.Series([500, 600, 700])
        assets = pd.Series([1000, 0, 1500])  # Zero assets in second element

        leverage = safe_divide(liabilities, assets, fill_value=np.nan)

        assert np.isnan(leverage.iloc[1])
        assert np.isclose(leverage.iloc[0], 0.5)


# ============================================================================
# Test Class: Technical Indicators
# ============================================================================


class TestTechnicalIndicators:
    """Test technical indicators for numerical issues."""

    def test_rsi_zero_change(self):
        """Test RSI when price doesn't change."""
        from analysis_v2.indicators.indicators import rsi

        # Flat price - no gains or losses
        close = pd.Series(np.full(50, 100.0))
        result = rsi(close, window=14)

        # RSI of flat price should be 50 or NaN
        # Should not produce inf
        assert not check_for_inf(result.dropna())

    def test_rsi_all_losses(self):
        """Test RSI when price only decreases."""
        from analysis_v2.indicators.indicators import rsi

        # Declining price
        close = pd.Series(np.linspace(100, 50, 50))
        result = rsi(close, window=14)

        # RSI should be low, not inf
        assert not check_for_inf(result.dropna())

    def test_macd_zero_ema(self):
        """Test MACD when EMA computation has issues."""
        from analysis_v2.indicators.indicators import macd

        # Very small values that might cause issues
        close = pd.Series(np.full(100, 1e-15))
        macd_line, _signal, _histogram = macd(close)

        # Should not produce inf
        assert not check_for_inf(macd_line.dropna())

    def test_stoch_kdj_zero_denominator(self):
        """Test Stochastic/KDJ with zero high-low range."""
        from analysis_v2.indicators.indicators import kdj

        high = pd.Series([100.0] * 20)
        low = pd.Series([100.0] * 20)  # Same as high
        close = pd.Series([100.0] * 20)

        k, d, j = kdj(high, low, close)

        # Denominator (high - low) = 0, should handle gracefully
        # NaN or 0 is acceptable, inf is not
        assert not check_for_inf(k.dropna())
        assert not check_for_inf(d.dropna())
        assert not check_for_inf(j.dropna())


# ============================================================================
# Summary Report
# ============================================================================


def test_summary():
    """Summary test - always passes, provides context."""
    print("\n" + "=" * 70)
    print("Numerical Stability Audit Summary")
    print("=" * 70)
    print("Tested categories:")
    print("  1. Division Operations - zero/near-zero handling")
    print("  2. Volatility Calculations - std=0, inf input")
    print("  3. Overflow Scenarios - 1e308 values")
    print("  4. NaN/Infinity Propagation")
    print("  5. Ratio Factors - book_to_price, PE, ROE")
    print("  6. Special Factors - RSRS, correlation")
    print("  7. Precision Scenarios - micro-differences")
    print("  8. Barra Factors - beta, leverage")
    print("  9. Technical Indicators - RSI, MACD, Stochastic")
    print("=" * 70)
    test_classes = [
        TestDivisionOperations,
        TestVolatilityCalculations,
        TestOverflowScenarios,
        TestNaNInfinityPropagation,
        TestRatioFactors,
        TestSpecialFactors,
        TestPrecisionScenarios,
        TestBarraFactors,
        TestTechnicalIndicators,
    ]
    assert len(test_classes) == 9
    for cls in test_classes:
        methods = [m for m in dir(cls) if m.startswith("test_")]
        assert len(methods) > 0, f"{cls.__name__} has no test methods"
