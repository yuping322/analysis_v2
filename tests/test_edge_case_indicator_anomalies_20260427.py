"""
Edge case tests for indicator module with data anomaly inputs.
Tests constant series, extreme values, single-row data, and pathological OHLC relationships.

Run with:
    python -m pytest tests/test_edge_case_indicator_anomalies_20260427.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from analysis_v2.indicators.indicators import (
    ma, ema, wma, macd, boll, sar, rsi, kdj, wr, cci,
    atr, volatility, obv, vwma, mfi,
    cross_up, cross_down, highest, lowest,
    bias, roc, momentum, adx, dmi, hhv, llv, sma
)

np.random.seed(42)


# ==============================================================================
# Test 1: Constant / flat price series
# ==============================================================================

class TestConstantSeriesIndicators:
    """Verify indicator behavior when all input values are identical."""

    def test_constant_rsi(self):
        """RSI on constant series: gain=0, loss=0, should not crash."""
        close = pd.Series([10.0] * 50)
        result = rsi(close, window=14)
        assert result.notna().any() or result.isna().all()

    def test_constant_macd(self):
        """MACD on constant series should produce zeros, not NaN."""
        close = pd.Series([50.0] * 60)
        dif, dea, macd_hist = macd(close)
        assert dif.iloc[-1] == pytest.approx(0.0, abs=1e-10)
        assert dea.iloc[-1] == pytest.approx(0.0, abs=1e-10)
        assert macd_hist.iloc[-1] == pytest.approx(0.0, abs=1e-10)

    def test_constant_boll(self):
        """Bollinger bands on constant series: std=0, upper=mid=lower."""
        close = pd.Series([100.0] * 30)
        upper, mid, lower = boll(close, window=20)
        assert upper.iloc[-1] == pytest.approx(mid.iloc[-1], abs=1e-10)
        assert lower.iloc[-1] == pytest.approx(mid.iloc[-1], abs=1e-10)

    def test_constant_atr(self):
        """ATR on constant OHLC should be zero."""
        high = pd.Series([10.0] * 30)
        low = pd.Series([10.0] * 30)
        close = pd.Series([10.0] * 30)
        result = atr(high, low, close, window=14)
        assert result.iloc[-1] == pytest.approx(0.0, abs=1e-10)

    def test_constant_kdj(self):
        """KDJ on constant series: high=low=close, denom=0."""
        high = pd.Series([10.0] * 20)
        low = pd.Series([10.0] * 20)
        close = pd.Series([10.0] * 20)
        k, d, j = kdj(high, low, close, n=9)
        assert k.iloc[-1] == pytest.approx(50.0, abs=1e-6)

    def test_constant_volatility(self):
        """Volatility on constant series should be zero."""
        close = pd.Series([25.0] * 30)
        result = volatility(close, window=20)
        assert result.iloc[-1] == pytest.approx(0.0, abs=1e-10)

    def test_constant_cci(self):
        """CCI on constant series: md=0 -> division by zero."""
        high = pd.Series([10.0] * 30)
        low = pd.Series([10.0] * 30)
        close = pd.Series([10.0] * 30)
        result = cci(high, low, close, window=14)
        assert result.iloc[-1] != result.iloc[-1] or np.isinf(result.iloc[-1])


# ==============================================================================
# Test 2: Single-row / minimal data
# ==============================================================================

class TestSingleRowIndicators:
    """Verify indicator behavior with minimal data."""

    def test_single_row_ma(self):
        close = pd.Series([10.0])
        result = ma(close, window=5)
        assert result.isna().all()

    def test_single_row_ema(self):
        close = pd.Series([10.0])
        result = ema(close, span=5)
        assert result.iloc[0] == pytest.approx(10.0)

    def test_single_row_macd(self):
        close = pd.Series([10.0])
        dif, dea, macd_hist = macd(close)
        assert abs(dif.iloc[-1]) < 1e-10

    def test_single_row_atr(self):
        high = pd.Series([10.5])
        low = pd.Series([9.5])
        close = pd.Series([10.0])
        result = atr(high, low, close, window=14)
        assert result.isna().all()

    def test_single_row_obv(self):
        """OBV on single row: direction.iloc[0] is set to 1, so OBV = volume."""
        close = pd.Series([10.0])
        volume = pd.Series([1000])
        result = obv(close, volume)
        assert result.iloc[0] == 1000.0

    def test_single_row_sar(self):
        high = pd.Series([10.5])
        low = pd.Series([9.5])
        result = sar(high, low)
        assert result.iloc[0] == pytest.approx(9.5)

    def test_two_row_cross(self):
        s1 = pd.Series([10.0, 12.0])
        s2 = pd.Series([11.0, 11.0])
        result = cross_up(s1, s2)
        assert result.iloc[0] is False
        assert result.iloc[1] is True


# ==============================================================================
# Test 3: NaN/Inf propagation
# ==============================================================================

class TestNaNInfPropagationIndicators:
    """Verify indicator behavior with NaN/Inf in input series."""

    def test_rsi_with_nan_in_middle(self):
        close = pd.Series([10.0, 11.0, np.nan, 12.0, 13.0, 14.0, 15.0, 16.0] * 5)
        result = rsi(close, window=5)
        assert len(result) == len(close)

    def test_macd_with_inf(self):
        close = pd.Series([10.0, 11.0, np.inf, 12.0, 13.0, 14.0] * 10)
        dif, dea, macd_hist = macd(close)
        assert len(dif) == len(close)

    def test_volatility_with_all_nan(self):
        close = pd.Series([np.nan] * 30)
        result = volatility(close, window=20)
        assert result.isna().all()

    def test_boll_with_nan_everywhere(self):
        close = pd.Series([np.nan] * 30)
        upper, mid, lower = boll(close, window=20)
        assert upper.isna().all()
        assert mid.isna().all()
        assert lower.isna().all()

    def test_atr_with_nan_ohlc(self):
        high = pd.Series([10.0, np.nan, 11.0, 10.5, 12.0] * 6)
        low = pd.Series([9.0, 8.5, np.nan, 9.5, 10.0] * 6)
        close = pd.Series([9.5, 10.0, 10.5, np.nan, 11.0] * 6)
        result = atr(high, low, close, window=14)
        assert len(result) == len(high)


# ==============================================================================
# Test 4: Extreme magnitude values
# ==============================================================================

class TestExtremeMagnitudeIndicators:
    """Verify indicator behavior with extreme numeric values."""

    def test_ma_with_very_large_values(self):
        close = pd.Series([1e307] * 30)
        result = ma(close, window=10)
        assert result.iloc[-1] == pytest.approx(1e307, rel=1e-5)

    def test_volatility_with_very_small_values(self):
        close = pd.Series([1e-300 + i * 1e-305 for i in range(50)])
        result = volatility(close, window=20)
        assert len(result) == 50

    def test_macd_with_mixed_extreme_values(self):
        close = pd.Series([1e100 if i % 2 == 0 else 1e-100 for i in range(60)])
        dif, dea, macd_hist = macd(close)
        assert len(dif) == 60

    def test_boll_with_negative_extreme_values(self):
        close = pd.Series([-1e150] * 30)
        upper, mid, lower = boll(close, window=20)
        assert mid.iloc[-1] == pytest.approx(-1e150, rel=1e-5)

    def test_sar_with_extreme_ohlc_range(self):
        high = pd.Series([1e100] * 20)
        low = pd.Series([1e-100] * 20)
        result = sar(high, low)
        assert len(result) == 20


# ==============================================================================
# Test 5: Pathological OHLC relationships
# ==============================================================================

class TestPathologicalOHLCRelationships:
    """Verify indicator behavior with unrealistic OHLC relationships."""

    def test_atr_with_close_greater_than_high(self):
        high = pd.Series([10.0] * 30)
        low = pd.Series([9.0] * 30)
        close = pd.Series([11.0] * 30)
        result = atr(high, low, close, window=14)
        assert result.notna().any()

    def test_atr_with_low_greater_than_high(self):
        high = pd.Series([9.0] * 30)
        low = pd.Series([11.0] * 30)
        close = pd.Series([10.0] * 30)
        result = atr(high, low, close, window=14)
        assert len(result) == 30

    def test_kdj_with_negative_prices(self):
        high = pd.Series([-1.0] * 20)
        low = pd.Series([-5.0] * 20)
        close = pd.Series([-3.0] * 20)
        k, d, j = kdj(high, low, close, n=9)
        assert len(k) == 20

    def test_wr_with_high_equals_low(self):
        high = pd.Series([10.0] * 30)
        low = pd.Series([10.0] * 30)
        close = pd.Series([10.0] * 30)
        result = wr(high, low, close, window=14)
        assert result.iloc[-1] != result.iloc[-1] or np.isinf(result.iloc[-1])

    def test_mfi_with_zero_volume(self):
        high = pd.Series([11.0] * 30)
        low = pd.Series([9.0] * 30)
        close = pd.Series([10.0] * 30)
        volume = pd.Series([0.0] * 30)
        result = mfi(high, low, close, volume, window=14)
        assert len(result) == 30

    def test_vwma_with_zero_volume(self):
        close = pd.Series([10.0] * 30)
        volume = pd.Series([0.0] * 30)
        result = vwma(close, volume, window=20)
        assert result.iloc[-1] != result.iloc[-1] or result.iloc[-1] == 0.0

    def test_roc_with_zero_prior(self):
        close = pd.Series([0.0, 10.0, 11.0, 12.0, 13.0] * 6)
        result = roc(close, window=5)
        assert np.isinf(result.iloc[5]) or result.iloc[5] != result.iloc[5]

    def test_bias_with_zero_ma(self):
        close = pd.Series([0.0] * 30)
        result = bias(close, window=10)
        assert result.iloc[-1] != result.iloc[-1] or np.isinf(result.iloc[-1])


# ==============================================================================
# Test 6: Empty and near-empty series
# ==============================================================================

class TestEmptySeriesIndicators:
    """Verify indicator behavior with empty or near-empty inputs."""

    def test_ma_empty_series(self):
        close = pd.Series([], dtype=float)
        result = ma(close, window=5)
        assert len(result) == 0

    def test_cross_up_empty_series(self):
        s1 = pd.Series([], dtype=float)
        s2 = pd.Series([], dtype=float)
        result = cross_up(s1, s2)
        assert len(result) == 0

    def test_highest_empty_series(self):
        s = pd.Series([], dtype=float)
        result = highest(s, window=5)
        assert len(result) == 0

    def test_ema_empty_series(self):
        s = pd.Series([], dtype=float)
        result = ema(s, span=5)
        assert len(result) == 0

    def test_macd_empty_series(self):
        close = pd.Series([], dtype=float)
        dif, dea, macd_hist = macd(close)
        assert len(dif) == 0
        assert len(dea) == 0
        assert len(macd_hist) == 0
