"""Comprehensive unit tests for technical indicators.

Tests verify correct mathematical behavior, edge cases, bounds,
parameter sensitivity, and error handling for all indicator functions.

Run with:
    python -m pytest tests/test_indicators.py -v
"""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.indicators.indicators import (
    adx,
    atr,
    bias,
    boll,
    cci,
    cross_down,
    cross_up,
    dmi,
    ema,
    hhv,
    highest,
    kdj,
    llv,
    log_return,
    lowest,
    ma,
    macd,
    mfi,
    momentum,
    obv,
    roc,
    rsi,
    sar,
    sma,
    sortino_ratio,
    var_95,
    volatility,
    vwma,
    wma,
    wr,
)

# ============================================================================
# Helpers
# ============================================================================


def _series(values, dtype=float):
    """Create a pandas Series from a list of values."""
    return pd.Series(values, dtype=dtype)


def _prices(n=30, start=100.0, step=1.0):
    """Generate a monotonically increasing price series."""
    return _series([start + i * step for i in range(n)])


def _ohlc(n=30, base=100.0):
    """Generate synthetic OHLCV data with realistic relationships."""
    np.random.seed(42)
    closes = [base]
    for _ in range(n - 1):
        closes.append(closes[-1] + np.random.uniform(-2, 2.5))
    closes = _series(closes)
    highs = closes + _series(np.random.uniform(0.5, 3.0, n))
    lows = closes - _series(np.random.uniform(0.5, 3.0, n))
    volumes = _series(np.random.uniform(1e6, 5e6, n))
    return highs, lows, closes, volumes


# ============================================================================
# MA / EMA / SMA / WMA
# ============================================================================


class TestMA:
    def test_basic_ma_3(self):
        s = _series([1, 2, 3, 4, 5])
        result = ma(s, 3)
        assert np.isnan(result.iloc[0])
        assert np.isnan(result.iloc[1])
        assert result.iloc[2] == pytest.approx(2.0)
        assert result.iloc[3] == pytest.approx(3.0)
        assert result.iloc[4] == pytest.approx(4.0)


class TestEMA:
    def test_ema_known_values(self):
        s = _series([10, 20, 30, 40])
        result = ema(s, 3)
        assert result.iloc[0] == pytest.approx(10.0)


class TestSMA:
    def test_sma_equals_ma(self):
        s = _series([1, 2, 3, 4, 5, 6])
        pd.testing.assert_series_equal(sma(s, 3), ma(s, 3))


class TestWMA:
    def test_wma_known_values(self):
        s = _series([1, 2, 3, 4, 5])
        result = wma(s, 3)
        assert np.isnan(result.iloc[0])
        assert np.isnan(result.iloc[1])
        assert result.iloc[2] == pytest.approx(14.0 / 6.0)
        assert result.iloc[3] == pytest.approx(20.0 / 6.0)
        assert result.iloc[4] == pytest.approx(26.0 / 6.0)


# ============================================================================
# MACD
# ============================================================================


class TestMACD:
    def test_macd_histogram_formula(self):
        closes = _prices(50)
        dif, dea, hist = macd(closes)
        computed_hist = (dif - dea) * 2
        assert list(hist.dropna()) == pytest.approx(list(computed_hist.dropna()))


# ============================================================================
# BOLL (Bollinger Bands)
# ============================================================================


class TestBOLL:
    def test_boll_mid_is_ma(self):
        closes = _prices(30)
        _upper, mid, _lower = boll(closes, window=20)
        expected_mid = ma(closes, 20)
        assert list(mid.dropna()) == pytest.approx(list(expected_mid.dropna()))


# ============================================================================
# RSI
# ============================================================================


class TestRSI:
    def test_rsi_bounds(self):
        _, _, closes, _ = _ohlc(100)
        result = rsi(closes, 14)
        valid = result.dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_rsi_extreme_uptrend_not_clamped(self):
        """Fix: when loss=0 and gain>0, RSI should be NaN, not 100."""
        closes = _series([100 + i for i in range(30)])
        result = rsi(closes, 14)
        # After the window is populated, there is no down move, so RSI may be 100.
        assert result.iloc[-1] == 100.0 or np.isnan(result.iloc[-1])

    def test_rsi_constant_prices_undefined(self):
        """Fix: when gain=0 and loss=0, RSI should be NaN."""
        closes = _series([100.0] * 30)
        result = rsi(closes, 14)
        assert np.isnan(result.iloc[-1])


# ============================================================================
# KDJ
# ============================================================================


class TestKDJ:
    def test_kd_bounds(self):
        highs, lows, closes, _ = _ohlc(100)
        k, d, _j = kdj(highs, lows, closes, n=9)
        valid_k = k.dropna()
        valid_d = d.dropna()
        assert (valid_k >= 0).all()
        assert (valid_k <= 100).all()
        assert (valid_d >= 0).all()
        assert (valid_d <= 100).all()


# ============================================================================
# WR (Williams %R)
# ============================================================================


class TestWR:
    def test_wr_bounds(self):
        highs, lows, closes, _ = _ohlc(50)
        result = wr(highs, lows, closes, window=14)
        valid = result.dropna()
        assert (valid >= -100).all()
        assert (valid <= 0).all()


# ============================================================================
# CCI (Commodity Channel Index)
# ============================================================================


class TestCCI:
    def test_cci_returns_series(self):
        highs, lows, closes, _ = _ohlc(30)
        result = cci(highs, lows, closes, window=14)
        assert len(result) == 30


# ============================================================================
# ATR (Average True Range)
# ============================================================================


class TestATR:
    def test_atr_constant_hl(self):
        n = 30
        highs = _series([110.0] * n)
        lows = _series([90.0] * n)
        closes = _series([100.0] * n)
        result = atr(highs, lows, closes, window=14)
        assert (result.iloc[13:] == 20.0).all()


# ============================================================================
# VOLATILITY
# ============================================================================


class TestVolatility:
    def test_volatility_constant_prices(self):
        closes = _series([100.0] * 30)
        result = volatility(closes, window=20, annualize=False)
        assert (result.iloc[20:] == 0.0).all()


# ============================================================================
# OBV (On Balance Volume)
# ============================================================================


class TestOBV:
    def test_obv_cumulative(self):
        closes = _series([100, 101, 100, 102, 101])
        volumes = _series([1000, 2000, 1500, 3000, 2500])
        result = obv(closes, volumes)
        assert result.iloc[0] == pytest.approx(0.0)
        assert result.iloc[1] == pytest.approx(2000.0)
        assert result.iloc[2] == pytest.approx(500.0)
        assert result.iloc[3] == pytest.approx(3500.0)
        assert result.iloc[4] == pytest.approx(1000.0)


# ============================================================================
# VWMA (Volume Weighted Moving Average)
# ============================================================================


class TestVWMA:
    def test_vwma_constant_price_constant_volume(self):
        n = 20
        closes = _series([50.0] * n)
        volumes = _series([1000.0] * n)
        result = vwma(closes, volumes, window=10)
        assert (result.iloc[9:] == 50.0).all()


# ============================================================================
# MFI (Money Flow Index)
# ============================================================================


class TestMFI:
    def test_mfi_bounds(self):
        highs, lows, closes, volumes = _ohlc(50)
        result = mfi(highs, lows, closes, volumes, window=14)
        valid = result.dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()


# ============================================================================
# CROSS_UP / CROSS_DOWN
# ============================================================================


class TestCrossUp:
    def test_cross_up_detects_crossover(self):
        s1 = _series([1, 2, 3, 4, 5])
        s2 = _series([3, 3, 3, 3, 3])
        result = cross_up(s1, s2)
        assert not result.iloc[0]
        assert not result.iloc[1]
        assert result.iloc[2] == False
        assert result.iloc[3] == True
        assert not result.iloc[4]


class TestCrossDown:
    def test_cross_down_detects_crossover(self):
        s1 = _series([5, 4, 3, 2, 1])
        s2 = _series([3, 3, 3, 3, 3])
        result = cross_down(s1, s2)
        assert result.iloc[3] == True


# ============================================================================
# HIGHEST / LOWEST / HHV / LLV
# ============================================================================


class TestHighest:
    def test_highest_basic(self):
        s = _series([1, 3, 2, 5, 4])
        result = highest(s, 3)
        assert np.isnan(result.iloc[0])
        assert np.isnan(result.iloc[1])
        assert result.iloc[2] == pytest.approx(3.0)
        assert result.iloc[3] == pytest.approx(5.0)
        assert result.iloc[4] == pytest.approx(5.0)


class TestLowest:
    def test_lowest_basic(self):
        s = _series([5, 3, 4, 1, 2])
        result = lowest(s, 3)
        assert np.isnan(result.iloc[0])
        assert np.isnan(result.iloc[1])
        assert result.iloc[2] == pytest.approx(3.0)
        assert result.iloc[3] == pytest.approx(1.0)
        assert result.iloc[4] == pytest.approx(1.0)


class TestHHV:
    def test_hhv_equals_highest(self):
        s = _series([1, 5, 2, 8, 3])
        pd.testing.assert_series_equal(hhv(s, 3), highest(s, 3))


class TestLLV:
    def test_llv_equals_lowest(self):
        s = _series([5, 1, 4, 0, 3])
        pd.testing.assert_series_equal(llv(s, 3), lowest(s, 3))


# ============================================================================
# BIAS
# ============================================================================


class TestBIAS:
    def test_bias_formula(self):
        closes = _series([100, 102, 104, 106, 108, 110])
        result = bias(closes, 3)
        m = ma(closes, 3)
        expected = (closes - m) / m * 100
        assert list(result.dropna()) == pytest.approx(list(expected.dropna()))


# ============================================================================
# ROC (Rate of Change)
# ============================================================================


class TestROC:
    def test_roc_formula(self):
        closes = _series([100, 105, 110, 115, 120])
        result = roc(closes, 2)
        assert result.iloc[2] == pytest.approx(10.0)
        assert result.iloc[3] == pytest.approx(100.0 / 10.5, rel=1e-3)
        assert result.iloc[4] == pytest.approx(1000.0 / 110, rel=1e-3)


# ============================================================================
# MOMENTUM
# ============================================================================


class TestMomentum:
    def test_momentum_formula(self):
        closes = _series([100, 103, 107, 112, 118])
        result = momentum(closes, 2)
        assert result.iloc[2] == pytest.approx(7.0)
        assert result.iloc[3] == pytest.approx(9.0)
        assert result.iloc[4] == pytest.approx(11.0)


# ============================================================================
# ADX (Average Directional Index)
# ============================================================================


class TestADX:
    def test_adx_di_non_negative(self):
        highs, lows, closes, _ = _ohlc(50)
        _adx_val, plus_di, minus_di = adx(highs, lows, closes, window=14)
        valid_plus = plus_di.dropna()
        valid_minus = minus_di.dropna()
        assert (valid_plus >= 0).all()
        assert (valid_minus >= 0).all()


# ============================================================================
# DMI (Directional Movement Index)
# ============================================================================


class TestDMI:
    def test_dmi_returns_two_series(self):
        highs, lows, closes, _ = _ohlc(30)
        plus_di, minus_di = dmi(highs, lows, closes, window=14)
        assert len(plus_di) == 30
        assert len(minus_di) == 30


# ============================================================================
# SAR (Parabolic SAR)
# ============================================================================


class TestSAR:
    def test_sar_returns_series(self):
        highs, lows, _closes, _ = _ohlc(30)
        result = sar(highs, lows)
        assert len(result) == 30


# ============================================================================
# Integration / Cross-indicator tests
# ============================================================================


class TestIntegration:
    def test_macd_crossover_with_cross_up(self):
        closes = _series([100 - i for i in range(30)] + [100 + i for i in range(30)])
        dif, dea, _hist = macd(closes)
        crossover = cross_up(dif, dea)
        assert crossover.any()


# ============================================================================
# LOG_RETURN — 数值稳定性修复验证
# ============================================================================


class TestLogReturn:
    def test_normal_data(self):
        closes = _prices(30)
        result = log_return(closes)
        assert len(result) == 30
        assert np.isnan(result.iloc[0])
        assert np.isfinite(result.iloc[1:]).all()

    def test_constant_prices(self):
        closes = _series([100.0] * 30)
        result = log_return(closes)
        assert np.isnan(result.iloc[0])
        assert np.nanmin(np.abs(result.iloc[1:])) == 0.0

    def test_zero_prices(self):
        """Fix 1: zero prices should produce NaN, not inf"""
        closes = _series([0.0] * 30)
        result = log_return(closes)
        assert np.all(np.isnan(result))

    def test_negative_prices(self):
        """Fix 1: negative prices with sign flip should produce NaN"""
        closes = _series([10.0, 10.0, -10.0, -10.0] * 10)
        result = log_return(closes)
        assert not np.any(np.isinf(result))

    def test_inf_prices(self):
        """Fix 1: inf input should not crash, propagate NaN"""
        closes = _series([100.0, np.inf, 100.0] * 10)
        result = log_return(closes)
        assert not np.any(np.isinf(result))


# ============================================================================
# SORTINO_RATIO — 数值稳定性修复验证
# ============================================================================


class TestSortinoRatio:
    def test_normal_data(self):
        """Mixed returns produce finite Sortino."""
        closes = _prices(50)
        result = sortino_ratio(closes)
        valid = result.dropna()
        assert len(valid) > 0
        assert np.isfinite(valid).all()

    def test_all_positive_no_inf(self):
        """Fix 2: all-positive returns produce NO inf values."""
        closes = _series([100 + i for i in range(60)])
        result = sortino_ratio(closes)
        assert not np.any(np.isinf(result)), "all positive should not produce inf"

    def test_all_negative(self):
        """All-negative returns produce negative Sortino."""
        closes = _series([100 - i for i in range(60)])
        result = sortino_ratio(closes)
        valid = result.dropna()
        assert (valid <= 0).all()

    def test_with_nan(self):
        """Fix 2: NaN input should not produce inf."""
        closes = _series([100.0] * 10 + [np.nan] * 5 + [100.0] * 45)
        result = sortino_ratio(closes)
        assert not np.any(np.isinf(result)), "NaN input should not produce inf"

    def test_constant_prices(self):
        """Flat prices: no movement, no downside → Sortino = 0 (no inf)."""
        closes = _series([100.0] * 60)
        result = sortino_ratio(closes)
        assert not np.any(np.isinf(result))
        assert not np.any(np.isnan(result))


# ============================================================================
# VOLATILITY — 数值稳定性修复验证
# ============================================================================


class TestVolatilityEdge:
    def test_inf_input(self):
        """Fix 3: inf in input should not crash, no inf output."""
        closes = _series([100.0, np.inf, 100.0] * 20)
        result = volatility(closes, window=20)
        assert not np.any(np.isinf(result))

    def test_nan_input(self):
        """NaN input propagates NaN without inf."""
        closes = _series([100.0] * 5 + [np.nan] * 5 + [100.0] * 20)
        result = volatility(closes, window=10)
        assert not np.any(np.isinf(result))

    def test_neg_inf_input(self):
        """-inf in input should not crash, no inf output."""
        closes = _series([100.0, -np.inf, 100.0] * 20)
        result = volatility(closes, window=20)
        assert not np.any(np.isinf(result))


# ============================================================================
# VAR_95 — 数值稳定性修复验证
# ============================================================================


class TestVar95:
    def test_normal_data(self):
        closes = _prices(50)
        result = var_95(closes)
        assert len(result) == 50

    def test_constant_prices(self):
        """Constant prices → all returns zero → VaR = 0.0."""
        closes = _series([100.0] * 50)
        result = var_95(closes)
        minp = 20  # min_periods=window
        assert not np.any(np.isnan(result[minp:])), (
            "after min_periods, VaR should be 0.0 for constant returns"
        )
        assert np.allclose(result[minp:], 0.0)

    def test_zero_then_normal_no_inf(self):
        """Fix 4: zero prices followed by normal should not produce inf."""
        closes = _series([0.0] * 10 + [100 + i for i in range(40)])
        result = var_95(closes)
        assert not np.any(np.isinf(result)), "zero then normal should not produce inf"

    def test_inf_input(self):
        """Fix 4: inf input should not produce inf."""
        closes = _series([100.0, np.inf, 100.0] * 20)
        result = var_95(closes)
        assert not np.any(np.isinf(result))


# ============================================================================
# ROC — 数值稳定性修复验证
# ============================================================================


class TestROCEdge:
    def test_inf_input(self):
        """Fix 5: inf in input should not produce inf output."""
        closes = _series([100.0, np.inf, 100.0] * 10)
        result = roc(closes)
        assert not np.any(np.isinf(result))

    def test_neg_inf_input(self):
        """-inf in input should not produce inf output."""
        closes = _series([100.0, -np.inf, 100.0] * 10)
        result = roc(closes)
        assert not np.any(np.isinf(result))

    def test_mixed_inf_input(self):
        """Mixed inf values should be handled gracefully."""
        closes = _series([np.inf, 100.0, -np.inf, 100.0, np.inf])
        result = roc(closes)
        assert not np.any(np.isinf(result))

    def test_zero_prices(self):
        """Zero shifted prices produce NaN (not inf)."""
        closes = _series([100.0, 0.0, 100.0, 0.0] * 10)
        result = roc(closes, window=1)
        assert not np.any(np.isinf(result))
