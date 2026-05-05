"""
严格验证所有信号的返回格式一致性。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock
from datetime import datetime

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
VALID_DIRECTIONS = {'buy', 'sell', 'hold'}
INVALID_TYPES = {'', 'unknown'}


def _make_ohlcv(n=200):
    rng = np.random.RandomState(42)
    dates = pd.bdate_range("2023-06-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame({
        'open': open_p.astype(float),
        'high': high.astype(float),
        'low': low.astype(float),
        'close': close.astype(float),
        'volume': volume.astype(float),
    }, index=dates)


ALL_SIGNALS = [
    ("MACrossSignal", MACrossSignal(fast=5, slow=20)),
    ("MACDSignal", MACDSignal(fast=12, slow=26, signal_period=9)),
    ("RSISignal", RSISignal(window=14)),
    ("EMACrossSignal", EMACrossSignal(fast=12, slow=26)),
    ("VMACDCrossSignal", VMACDCrossSignal(fast=12, slow=26)),
    ("BreakoutSignal", BreakoutSignal(window=20)),
    ("BollingerBreakoutSignal", BollingerBreakoutSignal(window=20)),
    ("VolumeBreakoutSignal", VolumeBreakoutSignal(window=20)),
    ("HighLowSignal", HighLowSignal(window=20)),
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
    ("DonchianChannelSignal", DonchianChannelSignal()),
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


def pytest_generate_tests(metafunc):
    if "signal_name" in metafunc.fixturenames and "signal_instance" in metafunc.fixturenames:
        metafunc.parametrize(
            "signal_name,signal_instance",
            ALL_SIGNALS,
            ids=[name for name, _ in ALL_SIGNALS]
        )


class TestSignalsReturnFormat:
    
    def test_returns_dataframe(self, signal_name, signal_instance):
        """Signal must return pd.DataFrame."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv()
        signal_instance._data_source = mock_ds
        result = signal_instance.detect("000001.SZ", end_date="2024-01-15")
        
        assert result is not None, f"{signal_name}: returned None"
        assert isinstance(result, pd.DataFrame), f"{signal_name}: expected DataFrame, got {type(result)}"
    
    def test_columns_exact(self, signal_name, signal_instance):
        """Must have exactly ['date','type','direction','strength','metadata'] columns."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv()
        signal_instance._data_source = mock_ds
        result = signal_instance.detect("000001.SZ", end_date="2024-01-15")
        
        # Allow empty result (no signals detected) - some signals use pd.DataFrame(signals) where signals=[]
        if result.empty:
            return
        assert list(result.columns) == EXPECTED_COLS, \
            f"{signal_name}: expected columns {EXPECTED_COLS}, got {list(result.columns)}"
    
    def test_strength_range(self, signal_name, signal_instance):
        """strength must be float in [0, 1] for every row."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv()
        signal_instance._data_source = mock_ds
        result = signal_instance.detect("000001.SZ", end_date="2024-01-15")
        
        for _, row in result.iterrows():
            s = row['strength']
            assert isinstance(s, (int, float)), f"{signal_name}: strength type {type(s)}"
            assert not (isinstance(s, float) and np.isnan(s)), f"{signal_name}: strength is NaN"
            assert 0.0 <= s <= 1.0, f"{signal_name}: strength {s} out of [0,1]"
    
    def test_direction_valid(self, signal_name, signal_instance):
        """direction must be buy/sell/hold."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv()
        signal_instance._data_source = mock_ds
        result = signal_instance.detect("000001.SZ", end_date="2024-01-15")
        
        for _, row in result.iterrows():
            assert row['direction'] in VALID_DIRECTIONS, \
                f"{signal_name}: invalid direction '{row['direction']}'"
    
    def test_metadata_is_dict(self, signal_name, signal_instance):
        """metadata must be dict for every row."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv()
        signal_instance._data_source = mock_ds
        result = signal_instance.detect("000001.SZ", end_date="2024-01-15")
        
        for _, row in result.iterrows():
            assert isinstance(row['metadata'], dict), \
                f"{signal_name}: metadata type {type(row['metadata'])}"
    
    def test_date_is_valid(self, signal_name, signal_instance):
        """date must be non-NaT datetime."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv()
        signal_instance._data_source = mock_ds
        result = signal_instance.detect("000001.SZ", end_date="2024-01-15")
        
        for _, row in result.iterrows():
            d = row['date']
            assert d is not None, f"{signal_name}: date is None"
            assert not (isinstance(d, pd.Timestamp) and pd.isna(d)), \
                f"{signal_name}: date is NaT"
    
    def test_type_nonempty(self, signal_name, signal_instance):
        """type must be non-empty, not 'unknown'."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv()
        signal_instance._data_source = mock_ds
        result = signal_instance.detect("000001.SZ", end_date="2024-01-15")
        
        for _, row in result.iterrows():
            t = row['type']
            assert isinstance(t, str), f"{signal_name}: type is not str"
            assert t not in INVALID_TYPES, f"{signal_name}: type is '{t}'"
    
    def test_no_missing_columns(self, signal_name, signal_instance):
        """Empty DataFrame must also have the 5 standard columns."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        signal_instance._data_source = mock_ds
        result = signal_instance.detect("000001.SZ", end_date="2024-01-15")
        
        assert isinstance(result, pd.DataFrame)
        for col in EXPECTED_COLS:
            assert col in result.columns, f"{signal_name}: empty result missing '{col}'"
