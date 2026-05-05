"""
信号性能基准测试。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock
import time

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

MAX_MS = 500  # Max allowed milliseconds per signal
BIG_N = 5000  # 20 years of daily data


def _make_big_ohlcv(n=BIG_N):
    rng = np.random.RandomState(42)
    dates = pd.bdate_range("2005-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame({
        'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume,
    }, index=dates)


ALL_SIGNALS = [
    ("MACrossSignal", MACrossSignal(5, 20)),
    ("MACDSignal", MACDSignal(12, 26, 9)),
    ("RSISignal", RSISignal(14)),
    ("EMACrossSignal", EMACrossSignal(12, 26)),
    ("VMACDCrossSignal", VMACDCrossSignal(12, 26)),
    ("BreakoutSignal", BreakoutSignal(20)),
    ("BollingerBreakoutSignal", BollingerBreakoutSignal(20)),
    ("VolumeBreakoutSignal", VolumeBreakoutSignal(20)),
    ("HighLowSignal", HighLowSignal(20)),
    ("RSIDivergenceSignal", RSIDivergenceSignal()),
    ("MACDDivergenceSignal", MACDDivergenceSignal()),
    ("BIASExtremeSignal", BIASExtremeSignal()),
    ("KDJSignal", KDJSignal()),
    ("WRSignal", WRSignal()),
    ("CCISignal", CCISignal()),
    ("GoldenCrossSignal", GoldenCrossSignal()),
    ("DeathCrossSignal", DeathCrossSignal()),
    ("GapUpSignal", GapUpSignal()),
    ("GapDownSignal", GapDownSignal()),
    ("ThreeRisingCandlesSignal", ThreeRisingCandlesSignal()),
    ("ThreeFallingCandlesSignal", ThreeFallingCandlesSignal()),
    ("BullishCandleSignal", BullishCandleSignal()),
    ("RegimeVolatilitySignal", RegimeVolatilitySignal()),
    ("RegimeTrendSignal", RegimeTrendSignal()),
    ("DojiSignal", DojiSignal()),
    ("HammerSignal", HammerSignal()),
    ("HangingManSignal", HangingManSignal()),
    ("ShootingStarSignal", ShootingStarSignal()),
    ("InvertedHammerSignal", InvertedHammerSignal()),
    ("EngulfingSignal", EngulfingSignal()),
    ("HaramiSignal", HaramiSignal()),
    ("MorningStarSignal", MorningStarSignal()),
    ("EveningStarSignal", EveningStarSignal()),
    ("PiercingLineSignal", PiercingLineSignal()),
    ("DarkCloudCoverSignal", DarkCloudCoverSignal()),
    ("ThreeWhiteBlackSignal", ThreeWhiteBlackSignal()),
    ("ADXTrendSignal", ADXTrendSignal()),
    ("DMICrossSignal", DMICrossSignal()),
    ("SARReversalSignal", SARReversalSignal()),
    ("TRIXSignal", TRIXSignal()),
    ("AroonSignal", AroonSignal()),
    ("SuperTrendSignal", SuperTrendSignal()),
    ("IchimokuSignal", IchimokuSignal()),
    ("DonchianChannelSignal", DonchianChannelSignal(20)),
    ("OBVDivergenceSignal", OBVDivergenceSignal()),
    ("MFIExtremeSignal", MFIExtremeSignal()),
    ("CMFSignal", CMFSignal()),
    ("VolumePriceTrendSignal", VolumePriceTrendSignal()),
    ("AccumDistSignal", AccumDistSignal()),
    ("VolumeClimaxSignal", VolumeClimaxSignal()),
    ("VolumeRatioSignal", VolumeRatioSignal()),
    ("TurnoverAnomalySignal", TurnoverAnomalySignal()),
    ("SupportBounceSignal", SupportBounceSignal()),
    ("ResistanceBreakSignal", ResistanceBreakSignal()),
    ("PivotPointSignal", PivotPointSignal()),
    ("FibonacciRetraceSignal", FibonacciRetraceSignal()),
    ("RoundNumberSignal", RoundNumberSignal()),
    ("MTFCrossSignal", MTFCrossSignal()),
    ("MTFRSISignal", MTFRSISignal()),
    ("MTFMACDSignal", MTFMACDSignal()),
    ("MTFBollingerSignal", MTFBollingerSignal()),
    ("VolatilityRegimeSignal", VolatilityRegimeSignal()),
    ("VIXStyleSignal", VIXStyleSignal()),
    ("VolatilityTermSignal", VolatilityTermSignal()),
    ("RVOLSignal", RVOLSignal()),
    ("VolatilityBreakoutSignal", VolatilityBreakoutSignal()),
    ("TailRiskSignal", TailRiskSignal()),
]

SLOW_SIGNALS = set()


def pytest_generate_tests(metafunc):
    if "signal_name" in metafunc.fixturenames and "signal_instance" in metafunc.fixturenames:
        metafunc.parametrize(
            "signal_name,signal_instance",
            ALL_SIGNALS,
            ids=[name for name, _ in ALL_SIGNALS]
        )


class TestSignalPerformance:
    
    def test_detect_under_500ms(self, signal_name, signal_instance):
        """Each signal's detect() should complete in under 500ms with 5000 rows."""
        df = _make_big_ohlcv()
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal_instance._data_source = mock_ds
        
        start = time.perf_counter()
        result = signal_instance.detect("000001.SZ", end_date="2025-01-15")
        elapsed = time.perf_counter() - start
        elapsed_ms = elapsed * 1000
        
        assert elapsed_ms < MAX_MS, \
            f"{signal_name}: {elapsed_ms:.0f}ms (limit {MAX_MS}ms)"
        
        # Verify result is still valid
        assert isinstance(result, pd.DataFrame)
    
    def test_detect_under_2000ms_with_large_data(self, signal_name, signal_instance):
        """Stress test with 20000 rows (80 years!). Must complete under 2s."""
        df = _make_big_ohlcv(n=20000)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal_instance._data_source = mock_ds
        
        start = time.perf_counter()
        result = signal_instance.detect("000001.SZ", end_date="2085-01-15")
        elapsed = time.perf_counter() - start
        elapsed_ms = elapsed * 1000
        
        assert elapsed_ms < 2000, \
            f"{signal_name}: {elapsed_ms:.0f}ms with 20K rows (limit 2000ms)"
        
        assert isinstance(result, pd.DataFrame)


class TestPerformanceReport:
    """Collect and report slow signals."""
    
    slow_signals = {}
    
    @pytest.mark.parametrize("name,signal", ALL_SIGNALS, ids=[n for n, _ in ALL_SIGNALS])
    def test_collect_slow_signals(self, name, signal):
        """Identify signals slower than 200ms."""
        df = _make_big_ohlcv()
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal._data_source = mock_ds
        
        # Warm up
        signal.detect("000001.SZ", end_date="2025-01-15")
        
        # Timed run
        start = time.perf_counter()
        for _ in range(3):
            signal.detect("000001.SZ", end_date="2025-01-15")
        elapsed = time.perf_counter() - start
        avg_ms = elapsed / 3 * 1000
        
        if avg_ms > 200:
            TestPerformanceReport.slow_signals[name] = avg_ms
    
    def test_report_slow_signals(self):
        """Report all signals slower than 200ms."""
        if not TestPerformanceReport.slow_signals:
            pytest.skip("No slow signals found")
        
        report = "\n".join(
            f"  {name}: {ms:.0f}ms"
            for name, ms in sorted(
                TestPerformanceReport.slow_signals.items(),
                key=lambda x: -x[1]
            )
        )
        pytest.fail(f"Slow signals (>200ms):\n{report}")
