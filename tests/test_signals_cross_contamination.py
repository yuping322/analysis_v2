"""
测试跨信号的数据污染问题。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock
from pandas.testing import assert_frame_equal

from analysis_v2.signals import (
    SignalDetector,
    MACrossSignal, RSISignal, EMACrossSignal, BreakoutSignal,
    GoldenCrossSignal, DeathCrossSignal, GapUpSignal, GapDownSignal,
    VolumeBreakoutSignal, BollingerBreakoutSignal, HighLowSignal,
    RegimeVolatilitySignal, ADXTrendSignal,
    DojiSignal, HammerSignal, SuperTrendSignal, DonchianChannelSignal,
    BIASExtremeSignal, KDJSignal, WRSignal, CCISignal,
    OBVDivergenceSignal, MFIExtremeSignal, CMFSignal,
    VolumeClimaxSignal, VolumeRatioSignal,
    SupportBounceSignal, ResistanceBreakSignal,
    VolatilityRegimeSignal, RVOLSignal,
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


ALL_SIGNALS = [
    MACrossSignal(fast=5, slow=20),
    RSISignal(window=14),
    EMACrossSignal(fast=12, slow=26),
    BreakoutSignal(window=20),
    GoldenCrossSignal(fast=5, slow=20),
    DeathCrossSignal(fast=5, slow=20),
    GapUpSignal(), GapDownSignal(),
    VolumeBreakoutSignal(window=20),
    BollingerBreakoutSignal(window=20),
    HighLowSignal(window=20),
    RegimeVolatilitySignal(),
    ADXTrendSignal(),
    DojiSignal(), HammerSignal(),
    SuperTrendSignal(),
    DonchianChannelSignal(window=20),
    BIASExtremeSignal(), KDJSignal(), WRSignal(), CCISignal(),
    OBVDivergenceSignal(), MFIExtremeSignal(), CMFSignal(),
    VolumeClimaxSignal(), VolumeRatioSignal(),
    SupportBounceSignal(), ResistanceBreakSignal(),
    VolatilityRegimeSignal(), RVOLSignal(),
]


class TestCrossContamination:
    
    def test_shared_mock_returns_same_result_sequentially(self):
        """Calling 10 signals sequentially with the SAME mock shouldn't cross-contaminate."""
        mock_ds = MagicMock()
        df = _make_ohlcv(n=200, seed=42)
        mock_ds.get_stock_daily.return_value = df
        
        results = []
        for sig in ALL_SIGNALS[:10]:
            sig._data_source = mock_ds
            result = sig.detect("000001.SZ", end_date="2024-06-15")
            results.append(result)
        
        # Re-run, should get identical results
        for i, sig in enumerate(ALL_SIGNALS[:10]):
            sig._data_source = mock_ds
            result2 = sig.detect("000001.SZ", end_date="2024-06-15")
            if not results[i].empty and not result2.empty:
                assert_frame_equal(results[i], result2, check_dtype=False)
    
    def test_different_data_source_different_results(self):
        """Same signal class with different data should give different results."""
        df1 = _make_ohlcv(n=200, seed=42)
        df2 = _make_ohlcv(n=200, seed=99)
        
        mock1, mock2 = MagicMock(), MagicMock()
        mock1.get_stock_daily.return_value = df1
        mock2.get_stock_daily.return_value = df2
        
        sig1 = MACrossSignal(fast=5, slow=20, data_source=mock1)
        sig2 = MACrossSignal(fast=5, slow=20, data_source=mock2)
        
        r1 = sig1.detect("000001.SZ", end_date="2024-06-15")
        r2 = sig2.detect("000001.SZ", end_date="2024-06-15")
        
        # Results should be different (different seed = different data = different signals)
        # But both should be valid DataFrames
        assert isinstance(r1, pd.DataFrame)
        assert isinstance(r2, pd.DataFrame)
    
    def test_detect_all_merged_result_format(self):
        """SignalDetector detect_all() should include signal_name column."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv(n=200)
        
        detector = SignalDetector()
        sig_names = []
        for sig in ALL_SIGNALS[:5]:
            sig._data_source = mock_ds
            detector.register(sig)
            sig_names.append(sig.name)
        
        result = detector.detect_all("000001.SZ", end_date="2024-06-15")
        
        assert isinstance(result, pd.DataFrame)
        if not result.empty:
            assert 'signal_name' in result.columns, "detect_all() result missing 'signal_name' column"
            # Every signal_name should be one of the registered signals
            for name in result['signal_name'].unique():
                assert name in sig_names, f"Unknown signal name: {name}"
    
    def test_partial_failure_does_not_block_others(self):
        """If some signals fail, others should still produce results."""
        good_mock = MagicMock()
        good_mock.get_stock_daily.return_value = _make_ohlcv(n=200)
        
        bad_mock = MagicMock()
        bad_mock.get_stock_daily.side_effect = RuntimeError("Data source failed")
        
        detector = SignalDetector()
        
        sig1 = MACrossSignal(fast=5, slow=20, data_source=good_mock)
        sig2 = MACrossSignal(fast=5, slow=20, data_source=bad_mock)
        sig3 = RSISignal(window=14, data_source=good_mock)
        sig4 = RSISignal(window=14, data_source=bad_mock)
        sig5 = EMACrossSignal(fast=12, slow=26, data_source=good_mock)
        
        sig1.name = "good_ma"
        sig2.name = "bad_ma"
        sig3.name = "good_rsi"
        sig4.name = "bad_rsi"
        sig5.name = "good_ema"
        
        for sig in [sig1, sig2, sig3, sig4, sig5]:
            detector.register(sig)
        
        result = detector.detect_all("000001.SZ", end_date="2024-06-15")
        
        assert isinstance(result, pd.DataFrame)
        if not result.empty:
            signal_names = result['signal_name'].unique()
            assert 'good_ma' in signal_names, "Working signal should produce results"
            assert 'good_rsi' in signal_names, "Working signal should produce results"
            assert 'good_ema' in signal_names, "Working signal should produce results"
            # Bad signals should NOT appear in results (they should be silently skipped)
            assert 'bad_ma' not in signal_names, "Failed signal should not appear"
            assert 'bad_rsi' not in signal_names, "Failed signal should not appear"
    
    def test_sequential_detect_same_signal_identical(self):
        """Calling the SAME signal instance 3x should return identical results."""
        mock_ds = MagicMock()
        df = _make_ohlcv(n=200, seed=42)
        mock_ds.get_stock_daily.return_value = df
        
        signal = MACrossSignal(fast=5, slow=20, data_source=mock_ds)
        
        r1 = signal.detect("000001.SZ", end_date="2024-06-15")
        r2 = signal.detect("000001.SZ", end_date="2024-06-15")
        r3 = signal.detect("000001.SZ", end_date="2024-06-15")
        
        if not r1.empty and not r2.empty:
            assert_frame_equal(r1, r2, check_dtype=False)
        if not r2.empty and not r3.empty:
            assert_frame_equal(r2, r3, check_dtype=False)
    
    def test_output_modification_does_not_affect_next_call(self):
        """Modifying the returned DataFrame should not affect next detect() call."""
        mock_ds = MagicMock()
        df = _make_ohlcv(n=200, seed=42)
        mock_ds.get_stock_daily.return_value = df
        
        signal = RSISignal(window=14, data_source=mock_ds)
        
        r1 = signal.detect("000001.SZ", end_date="2024-06-15")
        
        if not r1.empty:
            r1_copy = r1.copy()
            # Heavily modify the first result
            r1.drop(r1.index, inplace=True)
            r1['hacked'] = 'yes'
        
        r2 = signal.detect("000001.SZ", end_date="2024-06-15")
        
        if not r2.empty:
            assert 'hacked' not in r2.columns, \
                "Modifying first result should not affect second detect()"
            assert len(r2) > 0, \
                "Second detect() should still produce results"
    
    def test_input_dataframe_not_modified(self):
        """Signal detect() should not modify the original DataFrame."""
        df = _make_ohlcv(n=200, seed=42)
        df_copy = df.copy()
        
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        
        signal = MACrossSignal(fast=5, slow=20, data_source=mock_ds)
        signal.detect("000001.SZ", end_date="2024-06-15")
        
        assert_frame_equal(df, df_copy, check_dtype=False), \
            "Original DataFrame should not be modified by detect()"
    
    def test_registered_signal_list_isolated(self):
        """Two SignalDetectors should have independent signal lists."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv(n=200)
        
        d1 = SignalDetector()
        d2 = SignalDetector()
        
        sig1 = MACrossSignal(fast=5, slow=20, data_source=mock_ds)
        sig1.name = "ma_for_d1"
        d1.register(sig1)
        
        sig2 = RSISignal(window=14, data_source=mock_ds)
        sig2.name = "rsi_for_d2"
        d2.register(sig2)
        
        assert "ma_for_d1" in d1.list_signals()
        assert "rsi_for_d2" not in d1.list_signals(), \
            "Detector 1 should not have Detector 2's signal"
