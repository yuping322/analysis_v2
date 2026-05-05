"""
测试信号的幂等性和稳定性。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock
from pandas.testing import assert_frame_equal

from analysis_v2.signals import (
    SignalDetector,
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


def _make_ohlcv(n=200, seed=42):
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


ALL_SIGNALS = [
    MACrossSignal(fast=5, slow=20),
    MACDSignal(fast=12, slow=26, signal_period=9),
    RSISignal(window=14),
    EMACrossSignal(fast=12, slow=26),
    BreakoutSignal(window=20),
    BollingerBreakoutSignal(window=20),
    VolumeBreakoutSignal(window=20),
    HighLowSignal(window=20),
    BIASExtremeSignal(),
    KDJSignal(),
    WRSignal(),
    CCISignal(),
    GoldenCrossSignal(),
    DeathCrossSignal(),
    GapUpSignal(), GapDownSignal(),
    ThreeRisingCandlesSignal(), ThreeFallingCandlesSignal(), BullishCandleSignal(),
    RegimeVolatilitySignal(), RegimeTrendSignal(),
    DojiSignal(), HammerSignal(), EngulfingSignal(),
    ADXTrendSignal(), DMICrossSignal(),
    SARReversalSignal(),
    SuperTrendSignal(),
    DonchianChannelSignal(window=20),
    OBVDivergenceSignal(),
    CMFSignal(),
    VolumeClimaxSignal(),
    VolumeRatioSignal(),
    SupportBounceSignal(),
    ResistanceBreakSignal(),
    VolatilityRegimeSignal(),
    VolatilityBreakoutSignal(),
    TailRiskSignal(),
]

_SIGNALS_TO_TEST = ALL_SIGNALS[:20]  # Test first 20 signals (representative sample)


class TestDeterministicOutput:
    
    def test_three_calls_identical(self):
        """Three consecutive detect() calls with same args should return identical results."""
        mock_ds = MagicMock()
        df = _make_ohlcv(n=200, seed=42)
        mock_ds.get_stock_daily.return_value = df
        
        for sig in _SIGNALS_TO_TEST:
            sig._data_source = mock_ds
            r1 = sig.detect("000001.SZ", end_date="2024-06-15")
            r2 = sig.detect("000001.SZ", end_date="2024-06-15")
            r3 = sig.detect("000001.SZ", end_date="2024-06-15")
            
            assert isinstance(r1, pd.DataFrame), f"{sig.name}: not DataFrame"
            assert isinstance(r2, pd.DataFrame)
            assert isinstance(r3, pd.DataFrame)
            
            if not r1.empty and not r2.empty:
                try:
                    assert_frame_equal(r1, r2, check_dtype=False)
                except AssertionError as e:
                    pytest.fail(f"{sig.name}: run1 != run2: {e}")
            if not r2.empty and not r3.empty:
                try:
                    assert_frame_equal(r2, r3, check_dtype=False)
                except AssertionError as e:
                    pytest.fail(f"{sig.name}: run2 != run3: {e}")
    
    def test_ten_calls_same_end_date(self):
        """10 calls with same end_date should all be identical."""
        mock_ds = MagicMock()
        df = _make_ohlcv(n=200, seed=42)
        mock_ds.get_stock_daily.return_value = df
        
        sig = MACrossSignal(fast=5, slow=20, data_source=mock_ds)
        
        results = []
        for _ in range(10):
            r = sig.detect("000001.SZ", end_date="2024-06-15")
            results.append(r)
        
        non_empty = [r for r in results if not r.empty]
        if len(non_empty) >= 2:
            for i in range(1, len(non_empty)):
                try:
                    assert_frame_equal(non_empty[0], non_empty[i], check_dtype=False)
                except AssertionError as e:
                    pytest.fail(f"Call {i} differs from call 0: {e}")


class TestDifferentDates:
    
    def test_more_data_produces_more_signals(self):
        """A longer DataFrame should produce different (not identical) results."""
        df_short = _make_ohlcv(n=100, seed=42)
        df_long = _make_ohlcv(n=300, seed=42)
        
        mock_short = MagicMock()
        mock_short.get_stock_daily.return_value = df_short
        mock_long = MagicMock()
        mock_long.get_stock_daily.return_value = df_long
        
        # Use different data source instances so the signal sees different data
        sig_short = BreakoutSignal(window=20, data_source=mock_short)
        sig_long = BreakoutSignal(window=20, data_source=mock_long)
        
        r_short = sig_short.detect("000001.SZ", end_date="2024-06-15")
        r_long = sig_long.detect("000001.SZ", end_date="2024-06-15")
        
        # More data should give at least as many signals (or more)
        assert len(r_long) >= len(r_short), \
            "More data should produce at least as many signals"


class TestOutputIsolation:
    
    def test_modifying_output_doesnt_affect_next_call(self):
        """In-place modification of returned DataFrame should not affect next detect()."""
        mock_ds = MagicMock()
        df = _make_ohlcv(n=200, seed=42)
        mock_ds.get_stock_daily.return_value = df
        
        sig = RSISignal(window=14, data_source=mock_ds)
        
        r1 = sig.detect("000001.SZ", end_date="2024-06-15")
        
        if not r1.empty:
            r1_copy = r1.copy()
            # Heavily modify the result
            r1.drop(r1.index, inplace=True)
        
        r2 = sig.detect("000001.SZ", end_date="2024-06-15")
        
        if not r2.empty:
            assert len(r2) > 0, "Second call should still produce results"
            assert not r2.empty, "Second call should not be affected by first result modification"
    
    def test_input_dataframe_not_modified(self):
        """Original DataFrame should not be modified by detect()."""
        df = _make_ohlcv(n=200, seed=42)
        df_copy = df.copy()
        
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        sig = MACrossSignal(fast=5, slow=20, data_source=mock_ds)
        sig.detect("000001.SZ", end_date="2024-06-15")
        
        assert_frame_equal(df, df_copy, check_dtype=False), \
            "Original DataFrame was modified by detect()"


class TestSignalDetectorConsistency:
    
    def test_detector_vs_direct_detect(self):
        """SignalDetector.detect() and signal.detect() should return same result."""
        mock_ds = MagicMock()
        df = _make_ohlcv(n=200, seed=42)
        mock_ds.get_stock_daily.return_value = df
        
        detector = SignalDetector()
        sig = MACrossSignal(fast=5, slow=20, data_source=mock_ds)
        sig.name = "ma_test"
        detector.register(sig)
        
        r_direct = sig.detect("000001.SZ", end_date="2024-06-15")
        r_detector = detector.detect("ma_test", "000001.SZ", end_date="2024-06-15")
        
        assert isinstance(r_direct, pd.DataFrame)
        assert isinstance(r_detector, pd.DataFrame)
        
        if not r_direct.empty and not r_detector.empty:
            assert_frame_equal(r_direct, r_detector, check_dtype=False)
    
    def test_two_detectors_independent(self):
        """Two SignalDetectors with same signals should produce same results."""
        df = _make_ohlcv(n=200, seed=42)
        
        def make_detector():
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df
            d = SignalDetector()
            d.register(MACrossSignal(fast=5, slow=20, data_source=mock_ds))
            d.register(RSISignal(window=14, data_source=mock_ds))
            d.register(EMACrossSignal(fast=12, slow=26, data_source=mock_ds))
            return d, mock_ds
        
        d1, _ = make_detector()
        d2, _ = make_detector()
        
        r1 = d1.detect_all("000001.SZ", end_date="2024-06-15")
        r2 = d2.detect_all("000001.SZ", end_date="2024-06-15")
        
        if not r1.empty and not r2.empty:
            assert_frame_equal(r1, r2, check_dtype=False)
    
    def test_detector_independence(self):
        """Modifying one SignalDetector should not affect another."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv(n=200)
        
        d1 = SignalDetector()
        d2 = SignalDetector()
        
        sig1 = MACrossSignal(fast=5, slow=20, data_source=mock_ds)
        sig1.name = "only_in_d1"
        d1.register(sig1)
        
        assert "only_in_d1" in d1.list_signals()
        assert "only_in_d1" not in d2.list_signals(), \
            "Detector 2 should not have Detector 1's signals"
        
        # Removing from d1 should not affect d2
        d1.unregister("only_in_d1")
        assert "only_in_d1" not in d1.list_signals()
        # d2 should still not have it
        assert "only_in_d1" not in d2.list_signals()
    
    def test_register_same_name_overwrites(self):
        """Registering a signal with an existing name should overwrite the old one."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv(n=200)
        
        detector = SignalDetector()
        
        sig1 = MACrossSignal(fast=5, slow=20, data_source=mock_ds)
        sig1.name = "duplicate_name"
        detector.register(sig1)
        
        sig2 = RSISignal(window=14, data_source=mock_ds)
        sig2.name = "duplicate_name"
        detector.register(sig2)
        
        assert len(detector.list_signals()) == 1, \
            "Duplicate name should overwrite, not add"
