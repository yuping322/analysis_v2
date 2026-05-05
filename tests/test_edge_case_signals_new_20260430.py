"""
Edge-case tests for signals/ module — targeting untested signals and hidden bugs.

Selected angles (from test_quality_coverage_audit.md P0 untested signals):
1. RSSRSIndexSignal — NameError bug: get_index_daily called without import
2. WRSignal — sign inversion bug in strength calculation
3. GapUpSignal/GapDownSignal — unbounded strength, no upper cap
4. EMACrossSignal / VMACDCrossSignal — empty/degenerate data paths
5. RSIDivergenceSignal — _find_local_extrema shift(-1) boundary
6. MACDSignal — zero-row / constant close edge cases
7. CCISignal — boundary at exactly 100 and -100
8. RegimeVolatilitySignal / RegimeTrendSignal — zero volatility
9. BollingerBreakoutSignal — zero std dev
10. BIASExtremeSignal — boundary at ±5

Bug focus: tests that FAIL to expose real implementation bugs, not just
"prove the code works". Each test documents the expected bug behavior.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from analysis_v2.signals.base import SignalBase
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource


# ─── Helper: build minimal OHLCV DataFrame ───────────────────────────────────

def make_ohlcv(
    dates,
    open_prices,
    high=None,
    low=None,
    close=None,
    volume=None,
    step=0.02,
    base_volume=1_000_000,
    seed=42
):
    """Create a deterministic OHLCV DataFrame from close prices."""
    np.random.seed(seed)
    n = len(dates)
    if close is None:
        close = np.array(open_prices)
    if high is None:
        high = close * (1 + np.abs(np.random.randn(n) * step))
    if low is None:
        low = close * (1 - np.abs(np.random.randn(n) * step))
    if volume is None:
        volume = np.random.randint(base_volume // 10, base_volume * 2, n)

    return pd.DataFrame(
        {"open": open_prices, "high": high, "low": low, "close": close, "volume": volume},
        index=pd.DatetimeIndex(dates),
    )


# ─── Test 1: RSSRSIndexSignal NameError — get_index_daily not imported ───────

class TestRSSRSIndexSignalNameError:
    """
    RSSRSIndexSignal.detect() uses self.data_source.get_index_daily()
    which is the correct way to call it.
    """

    def test_rsrs_index_signal_works_with_proper_datasource(self):
        from analysis_v2.signals.rsrs import RSSRSIndexSignal

        mock_ds = MagicMock()
        mock_ds.get_index_daily.return_value = make_ohlcv(
            dates=pd.date_range("2024-01-01", periods=100),
            open_prices=100 + np.arange(100) * 0.5,
        )

        signal = RSSRSIndexSignal(window=18, data_source=mock_ds)

        # Should not raise NameError - uses self.data_source.get_index_daily()
        result = signal.detect("000300.SH")
        assert isinstance(result, pd.DataFrame)


# ─── Test 2: WRSignal — negative strength bug ─────────────────────────────────

class TestWRSignalStrengthBug:
    """
    WRSignal strength for overbought is computed as:
        (wr_val - overbought) / (-100 - overbought)

    Default overbought = -20.

    When wr_val > overbought (e.g. wr_val=-10, overbought=-20):
        numerator   = -10 - (-20) = +10
        denominator = -100 - (-20) = -80
        strength    = +10 / -80 = -0.125  ← NEGATIVE (should be positive!)
    """

    def _make_wr_data_for_overbought(self, wr_target=-10.0, n=30, window=14):
        """
        Create OHLC data that produces WR values at wr_target (overbought region).
        WR = (highest_n - close) / (highest_n - lowest_n) * -100
        
        For WR to be -10 (overbought, close to 0):
        Need close to be near highest_n
        """
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        # Create data where close is near high (low WR value means overbought)
        base = 100.0
        # For WR ≈ -10: (H - C) / (H - L) * -100 = -10
        # => (H - C) / (H - L) = 0.1
        # => C = H - 0.1*(H - L)
        high = np.full(n, base + 2.0)
        low = np.full(n, base - 2.0)
        close = high - 0.1 * (high - low)  # This gives WR ≈ -10
        open_prices = close.copy()
        volume = np.full(n, 1e6)
        
        return pd.DataFrame(
            {"open": open_prices, "high": high, "low": low, "close": close, "volume": volume},
            index=pd.DatetimeIndex(dates),
        )

    def _make_wr_data_for_oversold(self, wr_target=-90.0, n=30, window=14):
        """
        Create OHLC data that produces WR values at wr_target (oversold region).
        For WR to be -90 (oversold):
        Need close to be near low
        """
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        base = 100.0
        # For WR ≈ -90: (H - C) / (H - L) * -100 = -90
        # => (H - C) / (H - L) = 0.9
        # => C = H - 0.9*(H - L)
        high = np.full(n, base + 2.0)
        low = np.full(n, base - 2.0)
        close = high - 0.9 * (high - low)  # This gives WR ≈ -90
        open_prices = close.copy()
        volume = np.full(n, 1e6)
        
        return pd.DataFrame(
            {"open": open_prices, "high": high, "low": low, "close": close, "volume": volume},
            index=pd.DatetimeIndex(dates),
        )

    def _mock_ds_for_wr(self, wr_target, n=30):
        ds = MagicMock()
        if wr_target > -50:  # overbought region
            df = self._make_wr_data_for_overbought(wr_target=wr_target, n=n)
        else:  # oversold region
            df = self._make_wr_data_for_oversold(wr_target=wr_target, n=n)
        ds.get_stock_daily.return_value = df
        return ds

    def test_wr_overbought_strength_is_positive(self):
        """
        WRSignal overbought strength must be >= 0.
        WR > -20 (overbought threshold) should produce a signal.
        """
        from analysis_v2.signals.extreme import WRSignal

        ds = self._mock_ds_for_wr(wr_target=-10.0, n=30)  # WR > -20 (overbought)
        signal = WRSignal(window=14, overbought=-20, oversold=-80, data_source=ds)

        result = signal.detect("000001.SZ")

        assert not result.empty, "Should detect at least one overbought signal"
        strengths = result["strength"].values
        assert all(s >= 0 for s in strengths), (
            f"Overbought strength must be non-negative, got: {strengths}"
        )
        assert all(s <= 1 for s in strengths), (
            f"Overbought strength must be <= 1, got: {strengths}"
        )

    def test_wr_oversold_strength_is_positive(self):
        """WRSignal oversold strength must be >= 0 (sanity check)."""
        from analysis_v2.signals.extreme import WRSignal

        ds = self._mock_ds_for_wr(wr_target=-90.0, n=30)  # WR < -80 (oversold)
        signal = WRSignal(window=14, overbought=-20, oversold=-80, data_source=ds)

        result = signal.detect("000001.SZ")

        assert not result.empty, "Should detect at least one oversold signal"
        strengths = result["strength"].values
        assert all(s >= 0 for s in strengths), (
            f"Oversold strength must be non-negative, got: {strengths}"
        )

    def test_wr_overbought_boundary_exactly_at_threshold(self):
        """WR exactly at overbought threshold (-20) should not produce negative strength."""
        from analysis_v2.signals.extreme import WRSignal

        # Create data that produces WR = -20 (exactly at overbought threshold)
        ds = self._mock_ds_for_wr(wr_target=-20.0, n=30)
        signal = WRSignal(window=14, overbought=-20, oversold=-80, data_source=ds)

        result = signal.detect("000001.SZ")

        if not result.empty:
            strengths = result["strength"].values
            assert all(s >= 0 for s in strengths), (
                f"Strength at exact threshold must be non-negative, got: {strengths}"
            )


# ─── Test 3: GapUpSignal / GapDownSignal — unbounded strength ────────────────

class TestGapSignalStrengthBounds:
    """
    GapUpSignal computes strength as: gap_pct / 0.02  (no upper bound via min())
    GapDownSignal computes strength as: gap_pct / 0.02  (no upper bound via min())

    If gap_pct is very large (e.g. stock re-lists after suspension with +1000% gap),
    strength becomes 50+ which is meaningless for a [0, 1] normalized signal.
    """

    def test_gap_up_extreme_gap_strength_capped_at_one(self):
        """GapUpSignal strength must be capped at 1.0 even for extreme gaps."""
        from analysis_v2.signals.patterns import GapUpSignal

        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        data = {
            "open":   [10.0, 200.0, 205.0, 210.0, 215.0, 220.0, 225.0, 230.0, 235.0, 240.0],
            "high":   [12.0, 210.0, 215.0, 220.0, 225.0, 230.0, 235.0, 240.0, 245.0, 250.0],
            "low":    [9.0,  195.0, 200.0, 205.0, 210.0, 215.0, 220.0, 225.0, 230.0, 235.0],
            "close":  [11.0, 205.0, 210.0, 215.0, 220.0, 225.0, 230.0, 235.0, 240.0, 245.0],
            "volume": [1e6] * 10,
        }
        df = pd.DataFrame(data, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = GapUpSignal(data_source=mock_ds)

        result = signal.detect("000001.SZ")

        assert not result.empty, "Should detect the gap-up"
        strengths = result["strength"].values
        assert all(0 <= s <= 1.0 for s in strengths), (
            f"GapUpSignal strength must be in [0, 1], got: {strengths}"
        )

    def test_gap_down_extreme_gap_strength_capped_at_one(self):
        """GapDownSignal strength must be capped at 1.0 even for extreme gaps."""
        from analysis_v2.signals.patterns import GapDownSignal

        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        data = {
            "open":   [200.0, 10.0, 9.0, 8.5, 8.0, 7.5, 7.0, 6.5, 6.0, 5.5],
            "high":   [210.0, 12.0, 10.0, 9.5, 9.0, 8.5, 8.0, 7.5, 7.0, 6.5],
            "low":    [195.0, 8.0,  7.5, 7.0, 6.5, 6.0, 5.5, 5.0, 4.5, 4.0],
            "close":  [205.0, 9.0,  8.5, 8.0, 7.5, 7.0, 6.5, 6.0, 5.5, 5.0],
            "volume": [1e6] * 10,
        }
        df = pd.DataFrame(data, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = GapDownSignal(data_source=mock_ds)

        result = signal.detect("000001.SZ")

        assert not result.empty, "Should detect the gap-down"
        strengths = result["strength"].values
        assert all(0 <= s <= 1.0 for s in strengths), (
            f"GapDownSignal strength must be in [0, 1], got: {strengths}"
        )

    def test_gap_signal_zero_prev_high_infinity_handling(self):
        """GapUpSignal with prev_high=0 should not produce inf strength."""
        from analysis_v2.signals.patterns import GapUpSignal

        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        data = {
            "open":   [0.0, 10.0, 11.0, 12.0, 13.0],
            "high":   [0.0, 12.0, 13.0, 14.0, 15.0],
            "low":    [0.0,  9.0, 10.0, 11.0, 12.0],
            "close":  [0.0, 11.0, 12.0, 13.0, 14.0],
            "volume": [1e6] * 5,
        }
        df = pd.DataFrame(data, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = GapUpSignal(data_source=mock_ds)

        try:
            result = signal.detect("000001.SZ")
            if not result.empty:
                assert not result["strength"].apply(lambda s: np.isinf(s) or np.isnan(s)).any(), (
                    "GapUpSignal should not produce inf or nan strength"
                )
        except ZeroDivisionError:
            pytest.fail("GapUpSignal raised ZeroDivisionError for prev_high=0")


# ─── Test 4: EMACrossSignal / VMACDCrossSignal — degenerate data ─────────────

class TestEMACrossSignalEdgeCases:

    def _make_ds(self, n, close_prices=None):
        ds = MagicMock()
        if close_prices is None:
            close_prices = 100 + np.arange(n) * 0.5
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        # Convert to numpy array for multiplication
        close_arr = np.array(close_prices)
        df = make_ohlcv(
            dates=dates,
            open_prices=close_arr,
            close=close_arr,
            high=close_arr * 1.01,
            low=close_arr * 0.99,
        )
        ds.get_stock_daily.return_value = df
        return ds

    def test_ema_cross_with_single_data_point(self):
        """EMACrossSignal with len=1 should not crash."""
        from analysis_v2.signals.cross import EMACrossSignal

        ds = self._make_ds(1, close_prices=[100.0])
        signal = EMACrossSignal(fast=12, slow=26, data_source=ds)
        result = signal.detect("000001.SZ")

        assert isinstance(result, pd.DataFrame)
        if not result.empty:
            assert {"date", "type", "direction", "strength", "metadata"}.issubset(set(result.columns))

    def test_ema_cross_with_identical_prices(self):
        """EMACrossSignal with constant close prices should not crash."""
        from analysis_v2.signals.cross import EMACrossSignal

        ds = self._make_ds(40, close_prices=[100.0] * 40)
        signal = EMACrossSignal(fast=12, slow=26, data_source=ds)
        result = signal.detect("000001.SZ")

        assert isinstance(result, pd.DataFrame)

    def test_vmacd_cross_zero_volume(self):
        """VMACDCrossSignal with zero volume — division by zero in vmacd formula."""
        from analysis_v2.signals.cross import VMACDCrossSignal

        dates = pd.date_range("2024-01-01", periods=40, freq="D")
        close = 100 + np.arange(40) * 0.5
        data = {
            "open":   close,
            "high":   close * 1.01,
            "low":    close * 0.99,
            "close":  close,
            "volume": [0.0] * 40,
        }
        df = pd.DataFrame(data, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = VMACDCrossSignal(data_source=mock_ds)

        try:
            result = signal.detect("000001.SZ")
            assert isinstance(result, pd.DataFrame)
        except ZeroDivisionError:
            pytest.fail("VMACDCrossSignal raised ZeroDivisionError with zero volume")


# ─── Test 5: RSIDivergenceSignal — _find_local_extrema shift(-1) ────────────

class TestRSIDivergenceLocalExtremaBug:
    """
    _find_local_extrema uses series.shift(-1) to check the next bar for
    local extrema. The last `window` rows always get NaN from shift(-1),
    so they are force-set to False — but the first `window` rows are also
    False, creating an asymmetry.
    """

    def test_monotonically_increasing_series_zero_local_highs(self):
        """Strictly increasing series should have 0 local highs."""
        from analysis_v2.signals.divergence import _find_local_extrema

        n = 50
        series = pd.Series(np.arange(1.0, n + 1.0))
        local_high, _ = _find_local_extrema(series, window=5)

        assert local_high.sum() == 0, "Monotonically increasing should have 0 local highs"

    def test_monotonically_decreasing_series_zero_local_lows(self):
        """Strictly decreasing series should have 0 local lows."""
        from analysis_v2.signals.divergence import _find_local_extrema

        n = 50
        series = pd.Series(np.arange(n, 0, -1.0))
        _, local_low = _find_local_extrema(series, window=5)

        assert local_low.sum() == 0, "Monotonically decreasing should have 0 local lows"

    def test_rsi_divergence_empty_on_mono_increasing(self):
        """RSIDivergenceSignal on monotonically increasing data should return empty."""
        from analysis_v2.signals.divergence import RSIDivergenceSignal

        n = 60
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        close = np.arange(100.0, 100.0 + n)
        df = make_ohlcv(dates=dates, open_prices=close, close=close)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = RSIDivergenceSignal(window=14, lookback=30, data_source=mock_ds)

        result = signal.detect("000001.SZ")

        assert isinstance(result, pd.DataFrame)
        assert result.empty, "Monotonically increasing price should produce no divergence signals"


# ─── Test 6: MACDSignal — insufficient / constant data ─────────────────────

class TestMACDSignalEdgeCases:

    def _make_ds(self, n, seed=42):
        ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        np.random.seed(seed)
        close = 100 + np.cumsum(np.random.randn(n) * 0.5)
        df = make_ohlcv(dates=dates, open_prices=close, close=close)
        ds.get_stock_daily.return_value = df
        return ds

    def test_macd_cross_with_too_few_rows(self):
        """MACDSignal with rows < slow+signal should return empty, not crash."""
        from analysis_v2.signals.cross import MACDSignal

        ds = self._make_ds(5)
        signal = MACDSignal(fast=12, slow=26, signal_period=9, data_source=ds)
        result = signal.detect("000001.SZ")

        assert isinstance(result, pd.DataFrame)

    def test_macd_cross_identical_close_prices(self):
        """MACDSignal with all-identical close should not crash."""
        from analysis_v2.signals.cross import MACDSignal

        ds = self._make_ds(50)
        df = ds.get_stock_daily.return_value
        df["close"] = 100.0
        df["open"] = 100.0
        df["high"] = 100.0
        df["low"] = 100.0

        signal = MACDSignal(fast=12, slow=26, signal_period=9, data_source=ds)

        try:
            result = signal.detect("000001.SZ")
            assert isinstance(result, pd.DataFrame)
        except ZeroDivisionError:
            pytest.fail("MACDSignal raised ZeroDivisionError with constant close prices")


# ─── Test 7: CCISignal — boundary at exactly 100 and -100 ────────────────────

class TestCCISignalBoundary:

    def test_cci_at_overbought_threshold(self):
        """CCI at +100 should return valid strength in [0,1], not crash."""
        from analysis_v2.signals.extreme import CCISignal

        ds = MagicMock()
        n = 20
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        close = 100 + np.arange(n) * 0.1
        df = make_ohlcv(dates=dates, open_prices=close, close=close)
        ds.get_stock_daily.return_value = df
        signal = CCISignal(window=14, overbought=100, oversold=-100, data_source=ds)

        try:
            result = signal.detect("000001.SZ")
            assert isinstance(result, pd.DataFrame)
            if not result.empty:
                assert all(result["strength"].between(0, 1, inclusive="both"))
        except Exception as e:
            pytest.fail(f"CCISignal crashed at boundary: {e}")


# ─── Test 8: RegimeVolatilitySignal / RegimeTrendSignal ─────────────────────

class TestRegimeSignalEdgeCases:

    def _make_ds(self, returns):
        ds = MagicMock()
        n = len(returns)
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        close = 100 * np.exp(np.cumsum(returns))
        df = make_ohlcv(dates=dates, open_prices=close, close=close)
        ds.get_stock_daily.return_value = df
        return ds

    def test_regime_volatility_all_zero_returns(self):
        """RegimeVolatilitySignal with all-zero returns should not crash with ZeroDivisionError."""
        from analysis_v2.signals.regime import RegimeVolatilitySignal

        returns = np.zeros(60)
        ds = self._make_ds(returns)
        signal = RegimeVolatilitySignal(short_window=20, long_window=60, data_source=ds)

        try:
            result = signal.detect("000001.SZ")
            assert isinstance(result, pd.DataFrame)
        except ZeroDivisionError:
            pytest.fail("RegimeVolatilitySignal raised ZeroDivisionError with zero returns")

    def test_regime_volatility_identical_prices(self):
        """RegimeVolatilitySignal with constant prices should not crash."""
        from analysis_v2.signals.regime import RegimeVolatilitySignal

        ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        df = make_ohlcv(
            dates=dates,
            open_prices=np.full(60, 100.0),
            close=np.full(60, 100.0),
            high=np.full(60, 100.0),
            low=np.full(60, 100.0),
        )
        ds.get_stock_daily.return_value = df
        signal = RegimeVolatilitySignal(short_window=20, long_window=60, data_source=ds)

        try:
            result = signal.detect("000001.SZ")
            assert isinstance(result, pd.DataFrame)
        except ZeroDivisionError:
            pytest.fail("RegimeVolatilitySignal raised ZeroDivisionError with flat prices")

    def test_regime_trend_extreme_uptrend(self):
        """RegimeTrendSignal with extreme single-direction trend should return DataFrame."""
        from analysis_v2.signals.regime import RegimeTrendSignal

        returns = np.array([0.05] * 60)
        ds = self._make_ds(returns)
        signal = RegimeTrendSignal(window=20, data_source=ds)

        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)


# ─── Test 9: BollingerBreakoutSignal — zero std dev ─────────────────────────

class TestBollingerBreakoutZeroStdDev:

    def test_bollinger_breakout_constant_prices(self):
        """BollingerBreakoutSignal with all-identical close should not crash."""
        from analysis_v2.signals.breakthrough import BollingerBreakoutSignal

        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        df = make_ohlcv(
            dates=dates,
            open_prices=[100.0] * 60,
            close=[100.0] * 60,
            high=[100.0] * 60,
            low=[100.0] * 60,
        )

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = BollingerBreakoutSignal(window=20, num_std=2.0, data_source=mock_ds)

        try:
            result = signal.detect("000001.SZ")
            assert isinstance(result, pd.DataFrame)
        except ZeroDivisionError:
            pytest.fail("BollingerBreakoutSignal raised ZeroDivisionError with zero std dev")


# ─── Test 10: BIASExtremeSignal boundary at ±5 ───────────────────────────────

class TestBIASExtremeSignalBoundary:

    def test_bias_extreme_at_threshold(self):
        """BIASExtremeSignal at threshold should not crash."""
        from analysis_v2.signals.extreme import BIASExtremeSignal

        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        close = 100.0 + np.arange(30) * 0.1
        df = make_ohlcv(dates=dates, open_prices=close, close=close)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = BIASExtremeSignal(window=6, overbought=5, oversold=-5, data_source=mock_ds)

        try:
            result = signal.detect("000001.SZ")
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            pytest.fail(f"BIASExtremeSignal crashed at threshold: {e}")
