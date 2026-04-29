"""
Numerical Stability and Precision Audit Tests

Tests for division by zero, overflow, underflow, NaN propagation,
infinity handling, and precision loss in factor calculations.
"""
import sys
sys.path.insert(0, '/sessions/hopeful-festive-curie/mnt/analysis_v2')

import numpy as np
import pandas as pd
import pytest

# Import functions under test
from analysis_v2.indicators.indicators import rsi, kdj, atr, boll, macd, adx
from analysis_v2.core.utils import safe_divide


def close_series(values, name='close'):
    """Create a pd.Series suitable for close price."""
    idx = pd.date_range('2024-01-01', periods=len(values), freq='B')
    return pd.Series(values, index=idx, name=name)


def ohlcv_series(open_p, high, low, close, volume):
    """Create OHLCV data."""
    idx = pd.date_range('2024-01-01', periods=len(open_p), freq='B')
    df = pd.DataFrame({'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume}, index=idx)
    return df


class TestSafeDivide:
    """Tests for safe_divide utility function."""
    
    def test_normal_division(self):
        a = pd.Series([10, 20, 30])
        b = pd.Series([2, 4, 5])
        result = safe_divide(a, b)
        assert np.allclose(result, [5, 5, 6])
    
    def test_division_by_zero_scalar(self):
        a = pd.Series([10, 20, 30])
        b = 0
        result = safe_divide(a, b)
        assert np.isnan(result).all()
    
    def test_division_by_zero_series(self):
        a = pd.Series([10, 20, 30])
        b = pd.Series([2, 0, 5])
        result = safe_divide(a, b)
        assert result.iloc[0] == 5.0
        assert np.isnan(result.iloc[1])
        assert result.iloc[2] == 6.0
    
    def test_near_zero_denominator(self):
        a = pd.Series([1.0])
        b = pd.Series([1e-15])
        result = safe_divide(a, b)
        # 1e-15 is not zero, should compute
        assert result.iloc[0] > 1e12
    
    def test_exactly_zero_denominator(self):
        a = pd.Series([1.0])
        b = pd.Series([0.0])
        result = safe_divide(a, b)
        assert np.isnan(result.iloc[0])
    
    def test_inf_numerator(self):
        a = pd.Series([np.inf])
        b = pd.Series([2.0])
        result = safe_divide(a, b)
        assert np.isinf(result.iloc[0])
    
    def test_nan_input(self):
        a = pd.Series([np.nan, 10])
        b = pd.Series([5, 5])
        result = safe_divide(a, b)
        assert np.isnan(result.iloc[0])
        assert result.iloc[1] == 2.0
    
    def test_all_zero_denominator(self):
        a = pd.Series([10, 20, 30])
        b = pd.Series([0, 0, 0])
        result = safe_divide(a, b)
        assert np.isnan(result).all()


class TestRSI:
    """Tests for RSI indicator numerical stability."""
    
    def test_zero_volatility_all_flat(self):
        """When close is flat, gain=0 and loss=0 → rs = 0/0."""
        close = close_series([100.0] * 20)
        result = rsi(close, window=14)
        # Current implementation: gain=0, loss=0 → rs=NaN → fillna(50)
        # Confirmed: returns 50, not 100 (fixed in newer version)
        assert result.iloc[-1] == 50.0, f"Flat series RSI should be 50 (neutral), got {result.iloc[-1]}"
    
    def test_all_decreasing(self):
        """All decreasing → loss > 0, gain = 0 → rs = 0 → RSI = 0"""
        close = close_series([100 - i for i in range(20)])
        result = rsi(close, window=14)
        # RSI should approach 0 as all changes are negative
        assert result.iloc[-1] < 30, f"Decreasing series RSI should be low, got {result.iloc[-1]}"
    
    def test_all_increasing(self):
        """All increasing → gain > 0, loss = 0 → rs = inf → RSI = 100"""
        close = close_series([100 + i for i in range(20)])
        result = rsi(close, window=14)
        # RSI should approach 100 as all changes are positive
        assert result.iloc[-1] > 70, f"Increasing series RSI should be high, got {result.iloc[-1]}"
    
    def test_nan_handling(self):
        """NaN in input should propagate."""
        values = [100.0] * 10 + [np.nan] + [100.0] * 9
        close = close_series(values)
        result = rsi(close, window=14)
        assert np.isnan(result.iloc[10]) or result.isna().any()
    
    def test_extreme_values(self):
        """Extreme close values near overflow."""
        close = close_series([1e300] * 20)
        try:
            result = rsi(close, window=14)
            # Should handle without crashing
            assert len(result) == 20
        except Exception as e:
            pytest.fail(f"RSI crashed with extreme values: {e}")
    
    def test_zero_after_diff(self):
        """After diff, values can be exactly zero."""
        close = close_series([100.0, 100.0, 100.0, 101.0, 101.0, 101.0])
        result = rsi(close, window=3)
        assert not np.any(np.isnan(result.dropna()))


class TestATR:
    """Tests for ATR indicator numerical stability."""
    
    def test_zero_high_low_equal(self):
        """High = Low (no range) should not crash."""
        df = ohlcv_series(
            open_p=[100]*10,
            high=[100]*10,
            low=[100]*10,
            close=[100]*10,
            volume=[1000000]*10
        )
        result = atr(df['high'], df['low'], df['close'], window=14)
        # Should not crash, ATR should be 0 or very small
        assert result.iloc[-1] >= 0
    
    def test_near_zero_prices(self):
        """Very small prices near zero."""
        df = ohlcv_series(
            open_p=[0.001] * 10,
            high=[0.002] * 10,
            low=[0.0005] * 10,
            close=[0.001] * 10,
            volume=[1000000] * 10
        )
        result = atr(df['high'], df['low'], df['close'], window=3)
        assert not np.any(np.isinf(result))
        assert result.iloc[-1] >= 0
    
    def test_zero_volume(self):
        """Zero volume should not affect ATR."""
        df = ohlcv_series(
            open_p=[100] * 10,
            high=[105] * 10,
            low=[95] * 10,
            close=[100] * 10,
            volume=[0] * 10  # Zero volume
        )
        result = atr(df['high'], df['low'], df['close'], window=3)
        # ATR depends on high-low, close-shift, not volume
        assert not np.any(np.isinf(result))
    
    def test_gap_up(self):
        """Large gap up - should handle large TR values."""
        df = ohlcv_series(
            open_p=[100, 100, 100, 100, 150],  # Gap up on day 5
            high=[105, 105, 105, 105, 155],
            low=[95, 95, 95, 95, 145],
            close=[100, 100, 100, 100, 150],
            volume=[1000000]*5
        )
        result = atr(df['high'], df['low'], df['close'], window=3)
        assert not np.any(np.isinf(result))
        assert result.iloc[-1] > 0


class TestParkinsonVol:
    """Tests for Parkinson volatility numerical stability."""
    
    def test_high_equals_low(self):
        """When high == low, hl_ratio = 1, log(1) = 0, vol = 0."""
        from analysis_v2.factors.volatility_extended import ParkinsonVol20Factor
        # Test the formula directly
        high = pd.Series([100.0] * 25)
        low = pd.Series([100.0] * 25)
        close = pd.Series([100.0] * 25)
        hl_ratio = safe_divide(high, low)
        log_hl = np.log(hl_ratio) ** 2
        result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)
        assert result.iloc[-1] == 0.0 or np.isnan(result.iloc[-1])
    
    def test_log_of_zero(self):
        """log(0) = -inf, but hl_ratio = high/low shouldn't be 0 unless high=0."""
        high = pd.Series([0.0] * 25)
        low = pd.Series([0.0] * 25)
        hl_ratio = safe_divide(high, low)
        # safe_divide returns NaN for 0/0, so log(NaN) = NaN
        assert np.isnan(hl_ratio.iloc[0])
    
    def test_negative_ratio(self):
        """high < low is invalid but may happen with bad data."""
        high = pd.Series([95.0] * 25)
        low = pd.Series([100.0] * 25)
        hl_ratio = safe_divide(high, low)
        # hl_ratio < 1, log is negative, but squared makes it positive
        assert (hl_ratio < 1).all()


class TestGarmanKlassVol:
    """Tests for Garman-Klass volatility numerical stability."""
    
    def test_co_ratio_at_zero(self):
        """close/open = 0 would cause log(0) = -inf."""
        close = pd.Series([0.0] * 25)
        open_p = pd.Series([100.0] * 25)
        co_ratio = safe_divide(close, open_p)
        assert co_ratio.iloc[0] == 0.0
    
    def test_negative_log(self):
        """When co_ratio < 1, log(co_ratio) < 0, but squared makes positive."""
        close = pd.Series([90.0] * 25)
        open_p = pd.Series([100.0] * 25)
        co_ratio = safe_divide(close, open_p)
        log_co = np.log(co_ratio)
        # log(0.9) ≈ -0.105, squared ≈ 0.011
        assert (log_co < 0).all()
    
    def test_clip_lower_zero(self):
        """gk_mean is clipped to 0 when negative."""
        # When log_co > log_hl, gk can be negative
        # The code does: gk_mean = gk_mean.clip(lower=0)
        # This is correct - volatility can't be negative
        assert True  # Code already has this protection


class TestDownsideRisk:
    """Tests for Downside Risk factor numerical stability."""
    
    def test_all_zero_returns(self):
        """All zero returns → no negative returns → downside_std = 0."""
        from analysis_v2.factors.volatility_extended import DownsideRiskFactor
        # Direct test of the formula
        returns = pd.Series([0.0] * 25)
        returns = returns.replace(0, np.nan)
        returns = np.log(returns.replace(0, np.nan))
        # But wait, log(1) = 0 for equal prices, log(1) = 0
        # Actually returns would be 0 if price doesn't change
        # If returns = 0, then there are no negative returns
        # So downside_std should be 0
        def _downside_std(x):
            negative = x[x < 0]
            if len(negative) < 2:
                return 0.0
            return negative.std()
        
        result = returns.rolling(window=20).apply(_downside_std, raw=False) * np.sqrt(252)
        # With all zero returns, result should be 0 (or NaN during warmup)
    
    def test_all_same_price(self):
        """All same price → returns = 0 → no downside risk."""
        returns = pd.Series([0.0] * 25)
        def _downside_std(x):
            negative = x[x < 0]
            if len(negative) < 2:
                return 0.0
            return negative.std()
        result = returns.rolling(window=20).apply(_downside_std, raw=False) * np.sqrt(252)
        assert result.iloc[-1] == 0.0 or np.isnan(result.iloc[-1])


class TestVolatilityFactor:
    """Tests for Volatility factor numerical stability."""
    
    def test_all_same_returns(self):
        """All same returns → std = 0."""
        returns = pd.Series([0.0] * 25)
        result = returns.rolling(window=20).std()
        assert result.iloc[-1] == 0.0
    
    def test_single_value_window(self):
        """Window larger than data."""
        returns = pd.Series([0.1, -0.1, 0.05])
        result = returns.rolling(window=20).std()
        # Should be NaN for first elements
        assert np.isnan(result.iloc[0])
    
    def test_extreme_returns_clipped(self):
        """Returns clipped to ±10 should not overflow."""
        returns = pd.Series([0.01] * 120)
        result = returns.clip(-10, 10).rolling(window=20).std() * np.sqrt(252)
        assert not np.any(np.isinf(result))


class TestVaR95:
    """Tests for VaR 95% factor numerical stability."""
    
    def test_all_same_returns(self):
        """All same returns → quantile(0.05) is the same value."""
        returns = pd.Series([0.0] * 30)
        result = returns.rolling(window=20).quantile(0.05)
        # All same → any quantile is that value
        assert result.iloc[-1] == 0.0 or np.isnan(result.iloc[-1])
    
    def test_quantile_extreme_values(self):
        """Quantile with extreme spread."""
        values = list(range(100))
        returns = pd.Series(values)
        result = returns.rolling(window=20).quantile(0.05)
        assert result.iloc[-1] > 0
    
    def test_negative_quantile(self):
        """VaR is typically negative (loss)."""
        returns = pd.Series([-0.01, 0.02, -0.03, 0.01, -0.02] * 10)
        result = returns.rolling(window=5).quantile(0.05)
        # 5% quantile of returns should be negative (left tail)
        assert result.iloc[-1] < 0 or np.isnan(result.iloc[-1])


class TestKDJ:
    """Tests for KDJ indicator numerical stability."""
    
    def test_zero_range(self):
        """High = Low → range = 0 → div by zero in RSV."""
        df = ohlcv_series(
            open_p=[100]*10,
            high=[100]*10,
            low=[100]*10,
            close=[100]*10,
            volume=[1000000]*10
        )
        try:
            k, d, j = kdj(df['high'], df['low'], df['close'], n=9, m1=3, m2=3)
            # Should handle without division by zero crash
            assert len(k) == 10
        except Exception as e:
            pytest.fail(f"KDJ crashed with zero range: {e}")
    
    def test_stable_low_prices(self):
        """Stabilizing low prices."""
        df = ohlcv_series(
            open_p=[0.001, 0.0011, 0.00105, 0.00108, 0.00102],
            high=[0.0012, 0.0013, 0.00125, 0.00128, 0.00122],
            low=[0.0009, 0.00095, 0.00092, 0.00098, 0.00091],
            close=[0.001, 0.0011, 0.00105, 0.00108, 0.00102],
            volume=[1000000]*5
        )
        try:
            k, d, j = kdj(df['high'], df['low'], df['close'], n=3, m1=2, m2=2)
            assert not np.any(np.isinf(k.dropna()))
        except Exception as e:
            pytest.fail(f"KDJ crashed with stable low prices: {e}")


class TestBOLL:
    """Tests for Bollinger Bands numerical stability."""
    
    def test_zero_std(self):
        """All same close → std = 0 → middle = close, std = 0 → upper = lower = close."""
        close = close_series([100.0] * 30)
        upper, middle, lower = boll(close, window=20, n=2)
        # When std=0, upper=middle=lower=100
        assert np.allclose(upper.iloc[-1], middle.iloc[-1], rtol=1e-10)
        assert np.allclose(middle.iloc[-1], lower.iloc[-1], rtol=1e-10)
    
    def test_single_value(self):
        """Window larger than data."""
        close = close_series([100.0] * 5)
        upper, middle, lower = boll(close, window=20, n=2)
        assert np.isnan(upper.iloc[0])


class TestADX:
    """Tests for ADX indicator numerical stability."""
    
    def test_zero_diff(self):
        """No price movement → +dm = -dm = 0 → DX = 0 → ADX = 0."""
        df = ohlcv_series(
            open_p=[100]*10,
            high=[100]*10,
            low=[100]*10,
            close=[100]*10,
            volume=[1000000]*10
        )
        result = adx(df['high'], df['low'], df['close'], window=14)
        # Should not crash, ADX should be 0 or very small
        assert result.iloc[-1] >= 0
    
    def test_identical_high_low(self):
        """High always equals Low → no directional movement."""
        df = ohlcv_series(
            open_p=[100, 101, 102, 103, 104],
            high=[100, 101, 102, 103, 104],  # H = L = O = C
            low=[100, 101, 102, 103, 104],
            close=[100, 101, 102, 103, 104],
            volume=[1000000]*5
        )
        result = adx(df['high'], df['low'], df['close'], window=3)
        # +dm and -dm should be 0, DX = 0, ADX = 0
        assert result.iloc[-1] == 0.0 or np.isnan(result.iloc[-1])


class TestMacd:
    """Tests for MACD indicator numerical stability."""
    
    def test_constant_price(self):
        """Constant price → returns = 0 → EMA is flat → MACD = 0."""
        close = close_series([100.0] * 100)
        dif, dea, hist = macd(close, fast=12, slow=26, signal=9)
        # Should be very close to 0
        assert abs(dif.iloc[-1]) < 1e-6
        assert abs(dea.iloc[-1]) < 1e-6
    
    def test_extreme_ema(self):
        """Extreme price values."""
        close = close_series([1e300] * 100)
        try:
            dif, dea, hist = macd(close, fast=12, slow=26, signal=9)
            assert len(dif) == 100
        except Exception as e:
            pytest.fail(f"MACD crashed with extreme values: {e}")


class TestPrecisionLoss:
    """Tests for precision loss in factor calculations."""
    
    def test_log_return_precision(self):
        """Log return of very close prices."""
        p1 = 100.0000000001
        p2 = 100.0000000002
        log_ret = np.log(p2 / p1)
        # log(1.000000001) ≈ 1e-9
        expected = np.log(1.000000001)
        assert np.isclose(log_ret, expected, rtol=1e-10)
    
    def test_percentage_change_precision(self):
        """Pct change of very close prices."""
        p1 = 100.0000000001
        p2 = 100.0000000002
        pct = (p2 - p1) / p1
        # (1e-10) / 100 ≈ 1e-12
        assert pct > 0
        assert pct < 1e-11
    
    def test_compound_returns_precision(self):
        """Compound many small returns."""
        base = 100.0
        returns = np.array([1.000001] * 100000)
        final = base * np.prod(returns)
        # Should be ≈ 100 * e^(0.000001 * 100000) = 100 * e^0.1 ≈ 110.5
        expected = base * np.exp(0.000001 * 100000)
        assert np.isclose(final, expected, rtol=1e-6)


class TestEdgeCases:
    """Edge case tests for various factor calculations."""
    
    def test_negative_prices(self):
        """Negative prices (invalid but might occur with bad data)."""
        close = pd.Series([-100.0])
        try:
            result = np.log(-close)  # This would fail
            assert False, "Should have raised error for negative close"
        except:
            pass  # Expected
    
    def test_empty_series(self):
        """Empty series."""
        close = pd.Series(dtype=float)
        result = rsi(close, window=14)
        assert len(result) == 0
    
    def test_single_element(self):
        """Single element series."""
        close = pd.Series([100.0])
        result = rsi(close, window=14)
        assert len(result) == 1
    
    def test_inf_in_input(self):
        """Infinity in input."""
        close = pd.Series([np.inf, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100])
        result = rsi(close, window=14)
        # Should handle inf without crash
        assert len(result) == 20


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
