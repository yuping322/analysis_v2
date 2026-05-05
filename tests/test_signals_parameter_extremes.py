"""
测试信号在极端参数下的健壮性。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

from analysis_v2.signals import (
    MACrossSignal, MACDSignal, RSISignal, EMACrossSignal, VMACDCrossSignal,
    BreakoutSignal, BollingerBreakoutSignal, VolumeBreakoutSignal, HighLowSignal,
    RSIDivergenceSignal, MACDDivergenceSignal,
    BIASExtremeSignal, KDJSignal, WRSignal, CCISignal,
    GoldenCrossSignal, DeathCrossSignal, GapUpSignal, GapDownSignal,
    ThreeRisingCandlesSignal, ThreeFallingCandlesSignal, BullishCandleSignal,
    RegimeVolatilitySignal, RegimeTrendSignal,
    DojiSignal, HammerSignal, HangingManSignal, ShootingStarSignal,
    InvertedHammerSignal, EngulfingSignal, HaramiSignal,
    MorningStarSignal, EveningStarSignal, PiercingLineSignal,
    DarkCloudCoverSignal, ThreeWhiteBlackSignal,
    ADXTrendSignal, DMICrossSignal, SARReversalSignal, TRIXSignal,
    AroonSignal, SuperTrendSignal, IchimokuSignal, DonchianChannelSignal,
    OBVDivergenceSignal, MFIExtremeSignal, CMFSignal,
    VolumePriceTrendSignal, AccumDistSignal, VolumeClimaxSignal,
    VolumeRatioSignal, TurnoverAnomalySignal,
    SupportBounceSignal, ResistanceBreakSignal, PivotPointSignal,
    FibonacciRetraceSignal, RoundNumberSignal,
    MTFCrossSignal, MTFRSISignal, MTFMACDSignal, MTFBollingerSignal,
    VolatilityRegimeSignal, VIXStyleSignal, VolatilityTermSignal,
    RVOLSignal, VolatilityBreakoutSignal, TailRiskSignal,
)

EXPECTED_COLS = ['date', 'type', 'direction', 'strength', 'metadata']


def _make_ohlcv(n=100, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame({
        'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume,
    }, index=dates)


def _run_signal_test(signal, name, n_rows=200):
    """Helper: run a signal with standard mock data, catch exceptions."""
    mock_ds = MagicMock()
    mock_ds.get_stock_daily.return_value = _make_ohlcv(n=n_rows)
    signal._data_source = mock_ds
    try:
        result = signal.detect("000001.SZ", end_date="2024-06-15")
        assert isinstance(result, pd.DataFrame), f"{name}: not DataFrame"
        assert result is not None, f"{name}: returned None"
        if not result.empty:
            for col in EXPECTED_COLS:
                assert col in result.columns, f"{name}: missing '{col}'"
            for _, row in result.iterrows():
                assert 0.0 <= row['strength'] <= 1.0, \
                    f"{name}: strength {row['strength']} out of range"
                assert row['direction'] in ('buy', 'sell', 'hold'), \
                    f"{name}: invalid direction '{row['direction']}'"
    except Exception as e:
        pytest.fail(f"{name} crashed: {type(e).__name__}: {e}")


class TestWindowEqualsOne:
    
    def test_moving_average_signals_window_one(self):
        """Window=1 is the minimum. Should not crash."""
        for name, sig in [
            ("MACrossSignal(1,2)", MACrossSignal(fast=1, slow=2)),
            ("EMACrossSignal(1,2)", EMACrossSignal(fast=1, slow=2)),
            ("BreakoutSignal(1)", BreakoutSignal(window=1)),
            ("BollingerBreakout(1)", BollingerBreakoutSignal(window=1)),
            ("HighLowSignal(1)", HighLowSignal(window=1)),
            ("RSISignal(1)", RSISignal(window=1)),
            ("BIASExtreme(1)", BIASExtremeSignal(window=1)),
            ("KDJ(1)", KDJSignal(n=1)),
            ("WRSignal(1)", WRSignal(window=1)),
            ("CCISignal(1)", CCISignal(window=1)),
            ("VolumeBreakout(1)", VolumeBreakoutSignal(window=1)),
            ("ADX(1)", ADXTrendSignal(window=1)),
            ("DMI(1)", DMICrossSignal(window=1)),
            ("Donchian(1)", DonchianChannelSignal(window=1)),
            ("SuperTrend(1)", SuperTrendSignal(atr_window=1)),
            ("Aroon(1)", AroonSignal(window=1)),
            ("SupportBounce(1)", SupportBounceSignal(window=1)),
            ("ResistanceBreak(1)", ResistanceBreakSignal(window=1)),
            ("Donchian(1)", DonchianChannelSignal(window=1)),
        ]:
            _run_signal_test(sig, name)


class TestVeryLargeWindow:
    
    def test_large_window_signals(self):
        """Very large window should not crash. Signal may return empty but not crash."""
        for name, sig in [
            ("MACrossSignal(5,2000)", MACrossSignal(fast=5, slow=2000)),
            ("EMACrossSignal(5,2000)", EMACrossSignal(fast=5, slow=2000)),
            ("BreakoutSignal(2000)", BreakoutSignal(window=2000)),
            ("BollingerBreakout(2000)", BollingerBreakoutSignal(window=2000)),
            ("HighLowSignal(2000)", HighLowSignal(window=2000)),
            ("RSISignal(2000)", RSISignal(window=2000)),
            ("BIASExtreme(2000)", BIASExtremeSignal(window=2000)),
            ("VolBreakout(2000)", VolumeBreakoutSignal(window=2000)),
            ("SupportBounce(2000)", SupportBounceSignal(window=2000)),
            ("ResistanceBreak(2000)", ResistanceBreakSignal(window=2000)),
            ("VolRegime(2000)", VolatilityRegimeSignal(lookback=2000)),
            ("Donchian(2000)", DonchianChannelSignal(window=2000)),
        ]:
            _run_signal_test(sig, name)


class TestZeroAndNegativeParams:
    
    def test_volume_multiplier_zero_or_negative(self):
        """VolumeBreakoutSignal with multiplier=0 or multiplier=-1 should not crash."""
        for mult in [0, -1, -100]:
            sig = VolumeBreakoutSignal(multiplier=mult)
            _run_signal_test(sig, f"VolumeBreakout(mult={mult})")
    
    def test_inverted_thresholds(self):
        """Signals with inverted overbought/oversold should not crash."""
        for name, sig in [
            ("RSI(ob=30,os=70)", RSISignal(overbought=30, oversold=70)),
            ("WR(ob=-80,os=-20)", WRSignal(overbought=-80, oversold=-20)),
            ("CCI(ob=-100,os=100)", CCISignal(overbought=-100, oversold=100)),
            ("BIAS(ob=0,os=0)", BIASExtremeSignal(overbought=0, oversold=0)),
            ("BIAS(ob=-10,os=10)", BIASExtremeSignal(overbought=-10, oversold=10)),
        ]:
            _run_signal_test(sig, name)


class TestExtremeBollinger:
    
    def test_extreme_bollinger_params(self):
        """Bollinger with extreme num_std should not crash."""
        for std in [0.1, 0.5, 10, 100]:
            sig = BollingerBreakoutSignal(num_std=std)
            _run_signal_test(sig, f"Bollinger(std={std})")


class TestExtremeMACD:
    
    def test_extreme_macd_params(self):
        """MACD with extreme signal_period should not crash."""
        for period in [1, 2, 50, 100]:
            sig = MACDSignal(signal_period=period)
            _run_signal_test(sig, f"MACD(sp={period})")


class TestExtremeRegime:
    
    def test_extreme_regime_params(self):
        """Regime signals with extreme parameters should not crash."""
        for name, sig in [
            ("RegimeVol(1,2)", RegimeVolatilitySignal(short_window=1, long_window=2)),
            ("RegimeVol(500,1000)", RegimeVolatilitySignal(short_window=500, long_window=1000)),
            ("RegimeTrend(1)", RegimeTrendSignal(window=1)),
            ("RegimeTrend(500)", RegimeTrendSignal(window=500)),
        ]:
            _run_signal_test(sig, name)


class TestExtremeSar:
    
    def test_extreme_sar_params(self):
        """SAR with extreme acceleration factors should not crash."""
        for af in [0.0001, 0.5, 1.0]:
            sig = SARReversalSignal(af_start=af, af_increment=af, af_max=min(af * 2, 1.0))
            _run_signal_test(sig, f"SAR(af={af})")


class TestExtremePatternParams:
    
    def test_extreme_candlestick_params(self):
        """Candlestick signals with extreme params should not crash."""
        for name, sig in [
            ("Doji(br=0.5)", DojiSignal(body_ratio=0.5)),
            ("Doji(br=0.001)", DojiSignal(body_ratio=0.001)),
            ("Hammer(br=0.9)", HammerSignal(body_ratio=0.9)),
            ("Engulfing(min=10)", EngulfingSignal(min_ratio=10.0)),
            ("Engulfing(min=0.1)", EngulfingSignal(min_ratio=0.1)),
        ]:
            _run_signal_test(sig, name)


class TestExtremeTolerance:
    
    def test_extreme_support_resistance_params(self):
        """Support/resistance signals with extreme tolerance should not crash."""
        for name, sig in [
            ("SupportBounce(tol=0.5)", SupportBounceSignal(tolerance=0.5)),
            ("SupportBounce(tol=0.001)", SupportBounceSignal(tolerance=0.001)),
            ("ResistanceBreak(tol=0.5,vol=False)", ResistanceBreakSignal(vol_confirm=False)),
            ("RoundNumber(tol=50)", RoundNumberSignal(tolerance_pct=50.0)),
            ("RoundNumber(tol=0.01)", RoundNumberSignal(tolerance_pct=0.01)),
            ("Fibonacci(swing=2)", FibonacciRetraceSignal(auto_swing_window=2)),
            ("Fibonacci(swing=500)", FibonacciRetraceSignal(auto_swing_window=500)),
        ]:
            _run_signal_test(sig, name)
