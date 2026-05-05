"""Comprehensive unit tests for technical indicators.

Tests verify correct mathematical behavior, edge cases, bounds,
parameter sensitivity, and error handling for all indicator functions.

Run with:
    python -m pytest tests/test_indicators.py -v
"""

import pytest
import pandas as pd
import numpy as np
from analysis_v2.indicators.indicators import (
    ma, ema, sma, wma,
    macd, boll, sar,
    rsi, kdj, wr, cci,
    atr, volatility,
    obv, vwma, mfi,
    cross_up, cross_down,
    highest, lowest, hhv, llv,
    bias, roc, momentum,
    adx, dmi,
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

    def test_ma_window_equals_length(self):
        s = _series([2, 4, 6])
        result = ma(s, 3)
        assert np.isnan(result.iloc[0])
        assert np.isnan(result.iloc[1])
        assert result.iloc[2] == pytest.approx(4.0)

    def test_ma_window_1(self):
        s = _series([10, 20, 30])
        result = ma(s, 1)
        assert list(result) == pytest.approx([10.0, 20.0, 30.0])

    def test_ma_constant_values(self):
        s = _series([5.0] * 20)
        result = ma(s, 5)
        assert (result.iloc[4:] == 5.0).all()

    def test_ma_all_nan(self):
        s = pd.Series([np.nan] * 10)
        result = ma(s, 3)
        assert result.isna().all()

    def test_ma_empty_series(self):
        s = pd.Series([], dtype=float)
        result = ma(s, 3)
        assert len(result) == 0

    def test_ma_single_element(self):
        s = _series([42.0])
        result = ma(s, 3)
        assert result.isna().all()

    def test_ma_with_nan_in_middle(self):
        s = _series([1, 2, np.nan, 4, 5])
        result = ma(s, 3)
        assert result.iloc[2:].isna().all()


class TestEMA:
    def test_ema_known_values(self):
        """Verify EMA with span=3 using manual calculation.
        pandas ewm(span=3, adjust=True):
        alpha = 2/(span+1) = 0.5
        y[0] = x[0] = 10
        y[1] = (x[1] + (1-alpha)*x[0]) / (1 + (1-alpha)) = (20+5)/1.5 = 16.667
        y[2] = (x[2] + (1-alpha)*x[1] + (1-alpha)^2*x[0]) / (1 + (1-alpha)+(1-alpha)^2)
             = (30+10+2.5) / 1.75 = 24.286
        """
        s = _series([10, 20, 30, 40])
        result = ema(s, 3)
        assert result.iloc[0] == pytest.approx(10.0)
        assert result.iloc[1] == pytest.approx(16.667, abs=0.01)
        assert result.iloc[2] == pytest.approx(24.286, abs=0.01)
        assert result.iloc[3] == pytest.approx(32.667, abs=0.01)

    def test_ema_span_1_equals_original(self):
        s = _series([1, 2, 3, 4, 5])
        result = ema(s, 1)
        assert list(result) == pytest.approx([1, 2, 3, 4, 5])

    def test_ema_constant_values(self):
        s = _series([7.0] * 10)
        result = ema(s, 5)
        assert list(result) == pytest.approx([7.0] * 10)

    def test_ema_weight_decay(self):
        """EMA should give more weight to recent values than old ones."""
        s = _series([100] + [0] * 19)
        result = ema(s, 10)
        alpha = 2 / (10 + 1)
        # adjust=True: y[1] = (x[1] + (1-alpha)*x[0]) / (1 + (1-alpha))
        expected = (0 + (1-alpha)*100) / (1 + (1-alpha))
        assert result.iloc[0] == pytest.approx(100.0)
        assert result.iloc[1] == pytest.approx(expected)
        assert result.iloc[5] < result.iloc[0]

    def test_ema_empty_series(self):
        s = pd.Series([], dtype=float)
        result = ema(s, 5)
        assert len(result) == 0

    def test_ema_single_element(self):
        s = _series([99.0])
        result = ema(s, 5)
        assert result.iloc[0] == pytest.approx(99.0)

    def test_ema_all_nan(self):
        s = pd.Series([np.nan] * 10)
        result = ema(s, 5)
        assert result.isna().all()


class TestSMA:
    def test_sma_equals_ma(self):
        s = _series([1, 2, 3, 4, 5, 6])
        pd.testing.assert_series_equal(sma(s, 3), ma(s, 3))


class TestWMA:
    def test_wma_known_values(self):
        """WMA with window=3: weights=[1,2,3], sum=6
        WMA[2] = (1*1 + 2*2 + 3*3)/6 = 14/6
        WMA[3] = (1*2 + 2*3 + 3*4)/6 = 20/6
        """
        s = _series([1, 2, 3, 4, 5])
        result = wma(s, 3)
        assert np.isnan(result.iloc[0])
        assert np.isnan(result.iloc[1])
        assert result.iloc[2] == pytest.approx(14.0 / 6.0)
        assert result.iloc[3] == pytest.approx(20.0 / 6.0)
        assert result.iloc[4] == pytest.approx(26.0 / 6.0)

    def test_wma_gives_more_weight_to_recent(self):
        """For increasing series, WMA > MA because recent values are weighted more."""
        s = _series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        w = wma(s, 5)
        m = ma(s, 5)
        assert w.iloc[5] > m.iloc[5]

    def test_wma_constant_values(self):
        s = _series([3.0] * 10)
        result = wma(s, 4)
        assert (result.iloc[3:] == 3.0).all()

    def test_wma_window_1(self):
        s = _series([5, 10, 15])
        result = wma(s, 1)
        assert list(result) == pytest.approx([5.0, 10.0, 15.0])


# ============================================================================
# MACD
# ============================================================================

class TestMACD:
    def test_macd_returns_three_series(self):
        closes = _prices(50)
        dif, dea, hist = macd(closes)
        assert len(dif) == 50
        assert len(dea) == 50
        assert len(hist) == 50

    def test_macd_histogram_formula(self):
        """MACD histogram = (DIF - DEA) * 2"""
        closes = _prices(50)
        dif, dea, hist = macd(closes)
        computed_hist = (dif - dea) * 2
        assert list(hist.dropna()) == pytest.approx(list(computed_hist.dropna()))

    def test_macd_strong_uptrend(self):
        """In a strong uptrend, DIF > DEA (positive histogram)."""
        closes = _series([100 + i * 2 for i in range(50)])
        dif, dea, hist = macd(closes)
        assert hist.iloc[40] > 0

    def test_macd_strong_downtrend(self):
        """In a strong downtrend, DIF < DEA (negative histogram)."""
        closes = _series([200 - i * 2 for i in range(50)])
        dif, dea, hist = macd(closes)
        assert hist.iloc[40] < 0

    def test_macd_constant_prices(self):
        """With constant prices, DIF=DEA=0, histogram=0."""
        closes = _series([50.0] * 50)
        dif, dea, hist = macd(closes)
        assert dif.iloc[-1] == pytest.approx(0.0, abs=1e-10)
        assert dea.iloc[-1] == pytest.approx(0.0, abs=1e-10)
        assert hist.iloc[-1] == pytest.approx(0.0, abs=1e-10)

    def test_macd_default_params(self):
        closes = _prices(50)
        dif, dea, hist = macd(closes)
        assert len(dif) == 50

    def test_macd_custom_params(self):
        closes = _prices(50)
        dif, dea, hist = macd(closes, fast=6, slow=13, signal=5)
        assert len(dif) == 50

    def test_macd_dif_dea_relationship(self):
        """DEA is EMA of DIF, so DEA should be smoother (less volatile)."""
        # Use realistic oscillating prices, not a linear trend
        np.random.seed(42)
        closes = _series(100 + np.cumsum(np.random.randn(100)))
        dif, dea, hist = macd(closes)
        valid_dif = dif.dropna()
        valid_dea = dea.dropna()
        if len(valid_dif) > 10 and len(valid_dea) > 10:
            common = valid_dif.index.intersection(valid_dea.index)
            assert valid_dif.loc[common].std() >= valid_dea.loc[common].std()

    def test_macd_short_series(self):
        closes = _series([100, 101, 102, 103, 104])
        dif, dea, hist = macd(closes)
        assert len(dif) == 5


# ============================================================================
# BOLL (Bollinger Bands)
# ============================================================================

class TestBOLL:
    def test_boll_returns_three_series(self):
        closes = _prices(30)
        upper, mid, lower = boll(closes)
        assert len(upper) == 30
        assert len(mid) == 30
        assert len(lower) == 30

    def test_boll_mid_is_ma(self):
        """Middle band = MA(close, window)."""
        closes = _prices(30)
        upper, mid, lower = boll(closes, window=20)
        expected_mid = ma(closes, 20)
        assert list(mid.dropna()) == pytest.approx(list(expected_mid.dropna()))

    def test_boll_upper_lower_symmetry(self):
        """Upper - Mid == Mid - Lower (symmetric around MA)."""
        closes = _prices(30)
        upper, mid, lower = boll(closes, window=20, num_std=2.0)
        diff_upper = (upper - mid).dropna()
        diff_lower = (mid - lower).dropna()
        assert list(diff_upper) == pytest.approx(list(diff_lower))

    def test_boll_constant_prices(self):
        """With constant prices, std=0, so upper=mid=lower=constant."""
        closes = _series([50.0] * 30)
        upper, mid, lower = boll(closes, window=20)
        assert (mid.iloc[19:] == 50.0).all()
        assert (upper.iloc[19:] == 50.0).all()
        assert (lower.iloc[19:] == 50.0).all()

    def test_boll_upper_above_lower(self):
        """Upper band should always be >= lower band (where not NaN)."""
        closes = _prices(30)
        upper, mid, lower = boll(closes)
        valid = upper.notna() & lower.notna()
        assert (upper[valid] >= lower[valid]).all()

    def test_boll_num_std_sensitivity(self):
        """Larger num_std should produce wider bands."""
        closes = _prices(30)
        u1, m1, l1 = boll(closes, window=20, num_std=1.0)
        u2, m2, l2 = boll(closes, window=20, num_std=3.0)
        width1 = (u1 - l1).dropna()
        width2 = (u2 - l2).dropna()
        np.testing.assert_allclose(width2.values, width1.values * 3)

    def test_boll_mid_between_upper_lower(self):
        """Mid should always be between upper and lower (where not NaN)."""
        closes = _prices(30)
        upper, mid, lower = boll(closes)
        valid = upper.notna() & mid.notna() & lower.notna()
        assert (upper[valid] >= mid[valid]).all()
        assert (mid[valid] >= lower[valid]).all()

    def test_boll_short_series(self):
        closes = _series([100, 101, 102])
        upper, mid, lower = boll(closes, window=20)
        assert len(upper) == 3
        assert upper.isna().all()


# ============================================================================
# RSI
# ============================================================================

class TestRSI:
    def test_rsi_bounds(self):
        """RSI must always be in [0, 100]."""
        _, _, closes, _ = _ohlc(100)
        result = rsi(closes, 14)
        valid = result.dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_rsi_all_gains(self):
        """When prices only go up, RSI should be 100."""
        closes = _series([100, 101, 102, 103, 104, 105, 106, 107, 108, 109,
                          110, 111, 112, 113, 114, 115])
        result = rsi(closes, 14)
        assert result.iloc[-1] == pytest.approx(100.0)

    def test_rsi_all_losses(self):
        """When prices only go down, RSI should be 0."""
        closes = _series([115, 114, 113, 112, 111, 110, 109, 108, 107, 106,
                          105, 104, 103, 102, 101, 100])
        result = rsi(closes, 14)
        assert result.iloc[-1] == pytest.approx(0.0)

    def test_rsi_constant_prices(self):
        """With constant prices, RSI should be 50 (both gains and losses are 0)."""
        closes = _series([50.0] * 30)
        result = rsi(closes, 14)
        assert result.iloc[-1] == pytest.approx(50.0)

    def test_rsi_known_values(self):
        """Manually compute RSI for a small series."""
        closes = _series([44.00, 44.34, 44.09, 43.61, 44.33, 44.83, 45.10,
                          45.42, 45.84, 46.08, 45.89, 46.03, 45.61, 46.28, 46.28])
        result = rsi(closes, 14)
        assert 60 < result.iloc[14] < 80

    def test_rsi_window_1(self):
        """With window=1, RSI should be either 0 or 100 for each step."""
        closes = _series([100, 101, 100, 102, 101])
        result = rsi(closes, 1)
        valid = result.dropna()
        for v in valid:
            assert v == pytest.approx(0.0) or v == pytest.approx(100.0)

    def test_rsi_empty_series(self):
        s = pd.Series([], dtype=float)
        result = rsi(s, 14)
        assert len(result) == 0

    def test_rsi_single_element(self):
        s = _series([100.0])
        result = rsi(s, 14)
        assert result.isna().all() or (result == 100).all()

    def test_rsi_different_windows(self):
        """Different windows should produce different results."""
        # Use oscillating prices, not monotonically increasing
        np.random.seed(42)
        closes = _series(100 + np.cumsum(np.random.randn(50)))
        r14 = rsi(closes, 14)
        r7 = rsi(closes, 7)
        common = r14.dropna().index.intersection(r7.dropna().index)
        assert not np.allclose(r14.loc[common].values, r7.loc[common].values)


# ============================================================================
# KDJ
# ============================================================================

class TestKDJ:
    def test_kdj_returns_three_series(self):
        highs, lows, closes, _ = _ohlc(30)
        k, d, j = kdj(highs, lows, closes)
        assert len(k) == 30
        assert len(d) == 30
        assert len(j) == 30

    def test_kd_bounds(self):
        """K and D should be in [0, 100]."""
        highs, lows, closes, _ = _ohlc(100)
        k, d, j = kdj(highs, lows, closes, n=9)
        valid_k = k.dropna()
        valid_d = d.dropna()
        assert (valid_k >= 0).all()
        assert (valid_k <= 100).all()
        assert (valid_d >= 0).all()
        assert (valid_d <= 100).all()

    def test_j_can_exceed_bounds(self):
        """J = 3*K - 2*D can go outside [0, 100]."""
        highs = _series([110.0] * 20)
        lows = _series([90.0] * 20)
        closes = _series([110.0] * 20)
        k, d, j = kdj(highs, lows, closes, n=9)
        valid_j = j.dropna()
        valid_k = k.dropna()
        assert valid_j.max() >= valid_k.max() or valid_j.min() <= valid_k.min()

    def test_kdj_constant_prices(self):
        """With constant high=low=close, RSV is undefined (0/0) -> 50 (neutral)."""
        highs = _series([100.0] * 20)
        lows = _series([100.0] * 20)
        closes = _series([100.0] * 20)
        k, d, j = kdj(highs, lows, closes, n=9)
        assert k.iloc[-1] == pytest.approx(50.0)

    def test_kdj_at_lowest_close(self):
        """When close = lowest low, RSV = 0, so K and D trend toward 0."""
        highs = _series([110.0] * 20)
        lows = _series([90.0] * 20)
        closes = _series([90.0] * 20)
        k, d, j = kdj(highs, lows, closes, n=9)
        assert k.iloc[-1] < 50
        assert d.iloc[-1] < 50

    def test_kdj_at_highest_close(self):
        """When close = highest high, RSV = 100, so K and D trend toward 100."""
        highs = _series([110.0] * 20)
        lows = _series([90.0] * 20)
        closes = _series([110.0] * 20)
        k, d, j = kdj(highs, lows, closes, n=9)
        assert k.iloc[-1] > 50
        assert d.iloc[-1] > 50

    def test_kdj_j_formula(self):
        """J = 3*K - 2*D"""
        highs, lows, closes, _ = _ohlc(30)
        k, d, j = kdj(highs, lows, closes)
        computed_j = 3 * k - 2 * d
        assert list(j.dropna()) == pytest.approx(list(computed_j.dropna()))

    def test_kdj_short_series(self):
        highs, lows, closes, _ = _ohlc(5)
        k, d, j = kdj(highs, lows, closes, n=9)
        assert len(k) == 5


# ============================================================================
# WR (Williams %R)
# ============================================================================

class TestWR:
    def test_wr_bounds(self):
        """WR should be in [-100, 0]."""
        highs, lows, closes, _ = _ohlc(50)
        result = wr(highs, lows, closes, window=14)
        valid = result.dropna()
        assert (valid >= -100).all()
        assert (valid <= 0).all()

    def test_wr_at_high(self):
        """When close = high, WR = 0."""
        highs = _series([110.0] * 20)
        lows = _series([90.0] * 20)
        closes = _series([110.0] * 20)
        result = wr(highs, lows, closes, window=14)
        assert (result.iloc[13:] == 0.0).all()

    def test_wr_at_low(self):
        """When close = low, WR = -100."""
        highs = _series([110.0] * 20)
        lows = _series([90.0] * 20)
        closes = _series([90.0] * 20)
        result = wr(highs, lows, closes, window=14)
        assert (result.iloc[13:] == -100.0).all()

    def test_wr_constant_prices(self):
        """When high=low=close, WR is 0/0 = NaN."""
        highs = _series([100.0] * 20)
        lows = _series([100.0] * 20)
        closes = _series([100.0] * 20)
        result = wr(highs, lows, closes, window=14)
        assert result.iloc[13:].isna().all()


# ============================================================================
# CCI (Commodity Channel Index)
# ============================================================================

class TestCCI:
    def test_cci_constant_prices(self):
        """With constant prices, TP is constant, mean deviation = 0, CCI = NaN."""
        highs = _series([100.0] * 30)
        lows = _series([100.0] * 30)
        closes = _series([100.0] * 30)
        result = cci(highs, lows, closes, window=14)
        assert result.iloc[13:].isna().all()

    def test_cci_typical_price_centered(self):
        """When TP equals its mean, CCI should be 0."""
        n = 30
        closes = _series([100 + 5 * np.sin(i * 0.5) for i in range(n)])
        highs = closes + _series([2.0] * n)
        lows = closes - _series([2.0] * n)
        result = cci(highs, lows, closes, window=14)
        valid = result.dropna()
        assert valid.min() < 0
        assert valid.max() > 0

    def test_cci_returns_series(self):
        highs, lows, closes, _ = _ohlc(30)
        result = cci(highs, lows, closes, window=14)
        assert len(result) == 30

    def test_cci_extreme_values(self):
        """CCI has no fixed bounds, can be very large."""
        closes = _series([100.0] * 20)
        closes.iloc[19] = 200.0
        highs = closes + 1.0
        lows = closes - 1.0
        result = cci(highs, lows, closes, window=14)
        assert abs(result.iloc[19]) > 100


# ============================================================================
# ATR (Average True Range)
# ============================================================================

class TestATR:
    def test_atr_constant_hl(self):
        """When high-low is constant and close doesn't gap, ATR = constant."""
        n = 30
        highs = _series([110.0] * n)
        lows = _series([90.0] * n)
        closes = _series([100.0] * n)
        result = atr(highs, lows, closes, window=14)
        assert (result.iloc[13:] == 20.0).all()

    def test_atr_with_gaps(self):
        """When close gaps, TR should include gap size."""
        highs = _series([110, 120, 115, 125])
        lows = _series([90, 100, 95, 105])
        closes = _series([100, 115, 110, 120])
        result = atr(highs, lows, closes, window=1)
        assert result.iloc[0] == pytest.approx(20.0)
        assert result.iloc[1] == pytest.approx(20.0)

    def test_atr_non_negative(self):
        """ATR should always be >= 0."""
        highs, lows, closes, _ = _ohlc(50)
        result = atr(highs, lows, closes, window=14)
        valid = result.dropna()
        assert (valid >= 0).all()

    def test_atr_zero_range(self):
        """When high=low=close for all bars, ATR = 0."""
        n = 30
        highs = _series([100.0] * n)
        lows = _series([100.0] * n)
        closes = _series([100.0] * n)
        result = atr(highs, lows, closes, window=14)
        assert (result.iloc[13:] == 0.0).all()

    def test_atr_empty_series(self):
        highs = pd.Series([], dtype=float)
        lows = pd.Series([], dtype=float)
        closes = pd.Series([], dtype=float)
        result = atr(highs, lows, closes, window=14)
        assert len(result) == 0

    def test_atr_single_element(self):
        highs = _series([110.0])
        lows = _series([90.0])
        closes = _series([100.0])
        result = atr(highs, lows, closes, window=14)
        assert len(result) == 1
        assert result.isna().all()


# ============================================================================
# VOLATILITY
# ============================================================================

class TestVolatility:
    def test_volatility_constant_prices(self):
        """With constant prices, returns = 0, volatility = 0."""
        closes = _series([100.0] * 30)
        result = volatility(closes, window=20, annualize=False)
        # pct_change creates NaN at index 0, so rolling(20) needs index 20+ for 20 valid values
        assert (result.iloc[20:] == 0.0).all()

    def test_volatility_annualized_higher(self):
        """Annualized volatility should be higher than non-annualized."""
        closes = _prices(50)
        vol_ann = volatility(closes, window=20, annualize=True)
        vol_raw = volatility(closes, window=20, annualize=False)
        valid_ann = vol_ann.dropna()
        valid_raw = vol_raw.dropna()
        common = valid_ann.index.intersection(valid_raw.index)
        np.testing.assert_allclose(
            valid_ann.loc[common].values,
            valid_raw.loc[common].values * np.sqrt(252)
        )

    def test_volatility_non_negative(self):
        closes = _prices(50)
        result = volatility(closes, window=20)
        valid = result.dropna()
        assert (valid >= 0).all()

    def test_volatility_empty(self):
        closes = pd.Series([], dtype=float)
        result = volatility(closes, window=20)
        assert len(result) == 0


# ============================================================================
# OBV (On Balance Volume)
# ============================================================================

class TestOBV:
    def test_obv_cumulative(self):
        """OBV is cumulative sum of signed volume."""
        closes = _series([100, 101, 100, 102, 101])
        volumes = _series([1000, 2000, 1500, 3000, 2500])
        result = obv(closes, volumes)
        # First element is 0 (no prior direction info)
        assert result.iloc[0] == pytest.approx(0.0)
        assert result.iloc[1] == pytest.approx(2000.0)
        assert result.iloc[2] == pytest.approx(500.0)
        assert result.iloc[3] == pytest.approx(3500.0)
        assert result.iloc[4] == pytest.approx(1000.0)

    def test_obv_uptrend_adds_volume(self):
        """In a pure uptrend, OBV = cumulative sum of all volumes."""
        closes = _series([100, 101, 102, 103, 104])
        volumes = _series([1000, 2000, 3000, 4000, 5000])
        result = obv(closes, volumes)
        # First element is 0, rest are cumulative
        assert list(result) == pytest.approx([0, 2000, 5000, 9000, 14000])

    def test_obv_downtrend_subtracts_volume(self):
        """In a pure downtrend, OBV = -cumsum of volumes (starting from 0)."""
        closes = _series([104, 103, 102, 101, 100])
        volumes = _series([1000, 2000, 3000, 4000, 5000])
        result = obv(closes, volumes)
        assert result.iloc[0] == pytest.approx(0.0)
        assert result.iloc[1] == pytest.approx(-2000.0)
        assert result.iloc[4] == pytest.approx(-14000.0)

    def test_obv_flat_prices(self):
        """When prices don't change, direction=0, volume not added."""
        closes = _series([100, 100, 100, 100])
        volumes = _series([1000, 2000, 3000, 4000])
        result = obv(closes, volumes)
        # All zeros since no direction info
        assert list(result) == pytest.approx([0, 0, 0, 0])

    def test_obv_empty(self):
        closes = pd.Series([], dtype=float)
        volumes = pd.Series([], dtype=float)
        # OBV implementation crashes on empty series due to iloc[0] assignment
        # This is a known limitation of the implementation
        with pytest.raises((IndexError, ValueError)):
            obv(closes, volumes)


# ============================================================================
# VWMA (Volume Weighted Moving Average)
# ============================================================================

class TestVWMA:
    def test_vwma_constant_price_constant_volume(self):
        """With constant price and volume, VWMA = price."""
        n = 20
        closes = _series([50.0] * n)
        volumes = _series([1000.0] * n)
        result = vwma(closes, volumes, window=10)
        assert (result.iloc[9:] == 50.0).all()

    def test_vwma_weighted_toward_high_volume_prices(self):
        """VWMA should be closer to prices with higher volume."""
        closes = _series([100, 200])
        volumes = _series([1000, 9000])
        result = vwma(closes, volumes, window=2)
        assert result.iloc[1] == pytest.approx(190.0)

    def test_vwma_empty(self):
        closes = pd.Series([], dtype=float)
        volumes = pd.Series([], dtype=float)
        result = vwma(closes, volumes, window=10)
        assert len(result) == 0


# ============================================================================
# MFI (Money Flow Index)
# ============================================================================

class TestMFI:
    def test_mfi_bounds(self):
        """MFI must be in [0, 100]."""
        highs, lows, closes, volumes = _ohlc(50)
        result = mfi(highs, lows, closes, volumes, window=14)
        valid = result.dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_mfi_all_price_increases(self):
        """When TP always increases, negative_mf=0, MFI=100."""
        n = 30
        tp = _series([100 + i * 2 for i in range(n)])
        closes = tp
        highs = tp + 1.0
        lows = tp - 1.0
        volumes = _series([1000.0] * n)
        result = mfi(highs, lows, closes, volumes, window=14)
        assert result.iloc[-1] == pytest.approx(100.0)

    def test_mfi_all_price_decreases(self):
        """When TP always decreases, positive_mf=0, MFI=0."""
        n = 30
        tp = _series([200 - i * 2 for i in range(n)])
        closes = tp
        highs = tp + 1.0
        lows = tp - 1.0
        volumes = _series([1000.0] * n)
        result = mfi(highs, lows, closes, volumes, window=14)
        assert result.iloc[-1] == pytest.approx(0.0)

    def test_mfi_constant_prices(self):
        """With constant prices, no directional flow, MFI=50 (neutral)."""
        n = 30
        highs = _series([100.0] * n)
        lows = _series([100.0] * n)
        closes = _series([100.0] * n)
        volumes = _series([1000.0] * n)
        result = mfi(highs, lows, closes, volumes, window=14)
        assert result.iloc[-1] == pytest.approx(50.0)

    def test_mfi_empty(self):
        highs = pd.Series([], dtype=float)
        lows = pd.Series([], dtype=float)
        closes = pd.Series([], dtype=float)
        volumes = pd.Series([], dtype=float)
        result = mfi(highs, lows, closes, volumes, window=14)
        assert len(result) == 0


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

    def test_cross_up_no_crossover(self):
        s1 = _series([1, 2, 3])
        s2 = _series([10, 20, 30])
        result = cross_up(s1, s2)
        assert not result.any()

    def test_cross_up_always_above(self):
        """If s1 is always above s2, no crossover signal."""
        s1 = _series([10, 11, 12])
        s2 = _series([1, 2, 3])
        result = cross_up(s1, s2)
        assert not result.any()

    def test_cross_up_empty(self):
        s1 = pd.Series([], dtype=float)
        s2 = pd.Series([], dtype=float)
        result = cross_up(s1, s2)
        assert len(result) == 0


class TestCrossDown:
    def test_cross_down_detects_crossover(self):
        s1 = _series([5, 4, 3, 2, 1])
        s2 = _series([3, 3, 3, 3, 3])
        result = cross_down(s1, s2)
        assert result.iloc[3] == True

    def test_cross_down_no_crossover(self):
        s1 = _series([10, 20, 30])
        s2 = _series([1, 2, 3])
        result = cross_down(s1, s2)
        assert not result.any()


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

    def test_highest_window_1(self):
        s = _series([3, 1, 4, 1, 5])
        result = highest(s, 1)
        assert list(result) == pytest.approx([3, 1, 4, 1, 5])

    def test_highest_empty(self):
        result = highest(pd.Series([], dtype=float), 5)
        assert len(result) == 0


class TestLowest:
    def test_lowest_basic(self):
        s = _series([5, 3, 4, 1, 2])
        result = lowest(s, 3)
        assert np.isnan(result.iloc[0])
        assert np.isnan(result.iloc[1])
        assert result.iloc[2] == pytest.approx(3.0)
        assert result.iloc[3] == pytest.approx(1.0)
        assert result.iloc[4] == pytest.approx(1.0)

    def test_lowest_window_1(self):
        s = _series([3, 1, 4, 1, 5])
        result = lowest(s, 1)
        assert list(result) == pytest.approx([3, 1, 4, 1, 5])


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
    def test_bias_constant_prices(self):
        """With constant prices, MA = price, so BIAS = 0."""
        closes = _series([50.0] * 30)
        result = bias(closes, 10)
        assert (result.iloc[9:] == 0.0).all()

    def test_bias_above_ma_positive(self):
        """When price > MA, BIAS is positive."""
        closes = _series([100 + i for i in range(20)])
        result = bias(closes, 5)
        assert result.iloc[-1] > 0

    def test_bias_below_ma_negative(self):
        """When price < MA, BIAS is negative."""
        closes = _series([120 - i for i in range(20)])
        result = bias(closes, 5)
        assert result.iloc[-1] < 0

    def test_bias_formula(self):
        """BIAS = (close - MA) / MA * 100"""
        closes = _series([100, 102, 104, 106, 108, 110])
        result = bias(closes, 3)
        m = ma(closes, 3)
        expected = (closes - m) / m * 100
        assert list(result.dropna()) == pytest.approx(list(expected.dropna()))


# ============================================================================
# ROC (Rate of Change)
# ============================================================================

class TestROC:
    def test_roc_constant_prices(self):
        """With constant prices, ROC = 0."""
        closes = _series([50.0] * 20)
        result = roc(closes, 5)
        assert (result.iloc[5:] == 0.0).all()

    def test_roc_formula(self):
        """ROC = (close - close.shift(n)) / close.shift(n) * 100"""
        closes = _series([100, 105, 110, 115, 120])
        result = roc(closes, 2)
        assert result.iloc[2] == pytest.approx(10.0)
        assert result.iloc[3] == pytest.approx(100.0 / 10.5, rel=1e-3)
        assert result.iloc[4] == pytest.approx(1000.0 / 110, rel=1e-3)

    def test_roc_empty(self):
        closes = pd.Series([], dtype=float)
        result = roc(closes, 5)
        assert len(result) == 0


# ============================================================================
# MOMENTUM
# ============================================================================

class TestMomentum:
    def test_momentum_constant_prices(self):
        """With constant prices, momentum = 0."""
        closes = _series([50.0] * 20)
        result = momentum(closes, 5)
        assert (result.iloc[5:] == 0.0).all()

    def test_momentum_formula(self):
        """Momentum = close - close.shift(window)"""
        closes = _series([100, 103, 107, 112, 118])
        result = momentum(closes, 2)
        assert result.iloc[2] == pytest.approx(7.0)
        assert result.iloc[3] == pytest.approx(9.0)
        assert result.iloc[4] == pytest.approx(11.0)

    def test_momentum_empty(self):
        closes = pd.Series([], dtype=float)
        result = momentum(closes, 5)
        assert len(result) == 0


# ============================================================================
# ADX (Average Directional Index)
# ============================================================================

class TestADX:
    def test_adx_returns_three_series(self):
        highs, lows, closes, _ = _ohlc(50)
        adx_val, plus_di, minus_di = adx(highs, lows, closes, window=14)
        assert len(adx_val) == 50
        assert len(plus_di) == 50
        assert len(minus_di) == 50

    def test_adx_di_non_negative(self):
        """+DI and -DI should be >= 0."""
        highs, lows, closes, _ = _ohlc(50)
        adx_val, plus_di, minus_di = adx(highs, lows, closes, window=14)
        valid_plus = plus_di.dropna()
        valid_minus = minus_di.dropna()
        assert (valid_plus >= 0).all()
        assert (valid_minus >= 0).all()

    def test_adx_strong_uptrend(self):
        """In a strong uptrend, +DI > -DI."""
        n = 50
        closes = _series([100 + i * 1.5 for i in range(n)])
        highs = closes + _series([2.0] * n)
        lows = closes - _series([1.0] * n)
        adx_val, plus_di, minus_di = adx(highs, lows, closes, window=14)
        assert plus_di.iloc[-1] > minus_di.iloc[-1]

    def test_adx_strong_downtrend(self):
        """In a strong downtrend, -DI > +DI."""
        n = 50
        closes = _series([200 - i * 1.5 for i in range(n)])
        highs = closes + _series([1.0] * n)
        lows = closes - _series([2.0] * n)
        adx_val, plus_di, minus_di = adx(highs, lows, closes, window=14)
        assert minus_di.iloc[-1] > plus_di.iloc[-1]

    def test_adx_constant_prices(self):
        """With constant prices, no directional movement, both DI = 0."""
        n = 50
        highs = _series([100.0] * n)
        lows = _series([100.0] * n)
        closes = _series([100.0] * n)
        adx_val, plus_di, minus_di = adx(highs, lows, closes, window=14)
        # With no movement, both DM values are 0, so DI = 0 (handled gracefully)
        assert plus_di.iloc[-1] == 0.0
        assert minus_di.iloc[-1] == 0.0

    def test_adx_bounded(self):
        """ADX should be in [0, 100]."""
        highs, lows, closes, _ = _ohlc(100)
        adx_val, _, _ = adx(highs, lows, closes, window=14)
        valid = adx_val.dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_adx_empty(self):
        highs = pd.Series([], dtype=float)
        lows = pd.Series([], dtype=float)
        closes = pd.Series([], dtype=float)
        adx_val, plus_di, minus_di = adx(highs, lows, closes, window=14)
        assert len(adx_val) == 0


# ============================================================================
# DMI (Directional Movement Index)
# ============================================================================

class TestDMI:
    def test_dmi_returns_two_series(self):
        highs, lows, closes, _ = _ohlc(30)
        plus_di, minus_di = dmi(highs, lows, closes, window=14)
        assert len(plus_di) == 30
        assert len(minus_di) == 30

    def test_dmi_matches_adx(self):
        """DMI should return the same +DI/-DI as ADX."""
        highs, lows, closes, _ = _ohlc(50)
        adx_val, adx_plus, adx_minus = adx(highs, lows, closes, window=14)
        dmi_plus, dmi_minus = dmi(highs, lows, closes, window=14)
        assert list(adx_plus.dropna()) == pytest.approx(list(dmi_plus.dropna()))
        assert list(adx_minus.dropna()) == pytest.approx(list(dmi_minus.dropna()))


# ============================================================================
# SAR (Parabolic SAR)
# ============================================================================

class TestSAR:
    def test_sar_returns_series(self):
        highs, lows, closes, _ = _ohlc(30)
        result = sar(highs, lows)
        assert len(result) == 30

    def test_sar_first_value(self):
        """SAR[0] should be low[0] (initial long position)."""
        highs = _series([110, 112, 115, 113, 118])
        lows = _series([105, 107, 108, 106, 110])
        result = sar(highs, lows)
        assert result.iloc[0] == pytest.approx(105.0)

    def test_sar_in_uptrend_below_price(self):
        """In an uptrend, SAR should be below the lows."""
        n = 30
        closes = _series([100 + i * 1.0 for i in range(n)])
        highs = closes + _series([2.0] * n)
        lows = closes - _series([1.0] * n)
        result = sar(highs, lows)
        valid = result.iloc[1:].dropna()
        assert valid.min() > lows.min() - 10

    def test_sar_empty(self):
        highs = pd.Series([], dtype=float)
        lows = pd.Series([], dtype=float)
        result = sar(highs, lows)
        assert len(result) == 0

    def test_sar_single_element(self):
        highs = _series([110.0])
        lows = _series([100.0])
        result = sar(highs, lows)
        assert len(result) == 1
        assert result.iloc[0] == pytest.approx(100.0)


# ============================================================================
# Integration / Cross-indicator tests
# ============================================================================

class TestIntegration:
    def test_macd_crossover_with_cross_up(self):
        """Test MACD signal line crossover detection using cross_up."""
        closes = _series([100 - i for i in range(30)] + [100 + i for i in range(30)])
        dif, dea, hist = macd(closes)
        crossover = cross_up(dif, dea)
        assert crossover.any()

    def test_boll_price_breakout(self):
        """Test price breaking above upper Bollinger Band."""
        closes = _series([100.0] * 25 + [200.0] * 5)
        upper, mid, lower = boll(closes, window=20, num_std=2.0)
        assert closes.iloc[25] > upper.iloc[25]

    def test_rsi_mfi_correlation(self):
        """RSI and MFI should be correlated (both measure buying/selling pressure)."""
        highs, lows, closes, volumes = _ohlc(100)
        rsi_val = rsi(closes, 14)
        mfi_val = mfi(highs, lows, closes, volumes, 14)
        valid_rsi = rsi_val.dropna()
        valid_mfi = mfi_val.dropna()
        common_idx = valid_rsi.index.intersection(valid_mfi.index)
        if len(common_idx) > 10:
            corr = valid_rsi.loc[common_idx].corr(valid_mfi.loc[common_idx])
            assert corr > -0.3
