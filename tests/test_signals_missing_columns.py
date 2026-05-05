"""
测试数据源缺失列时的信号健壮性。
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
    PEGSignal, PERatioSignal, PBRatioSignal, ROEExtremeSignal,
    EarningsSurpriseSignal, CashFlowQualitySignal, FinancialHealthSignal,
)

EXPECTED_COLS = ['date', 'type', 'direction', 'strength', 'metadata']


def _make_ohlcv(n=100, columns=None):
    """Create OHLCV with optional columns. Default is all 5 cols."""
    if columns is None:
        columns = ['open', 'high', 'low', 'close', 'volume']
    
    rng = np.random.RandomState(42)
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1000000, 10000000, n)
    
    data = {}
    col_map = {'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume}
    for col in columns:
        if col in col_map:
            data[col] = col_map[col]
    
    return pd.DataFrame(data, index=dates)


ALL_SIGNALS = [
    ("MACrossSignal", MACrossSignal(5, 20)),
    ("RSISignal", RSISignal(14)),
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
    ("EngulfingSignal", EngulfingSignal()),
    ("HaramiSignal", HaramiSignal()),
    ("MorningStarSignal", MorningStarSignal()),
    ("ADXTrendSignal", ADXTrendSignal()),
    ("DMICrossSignal", DMICrossSignal()),
    ("SARReversalSignal", SARReversalSignal()),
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
    ("SupportBounceSignal", SupportBounceSignal()),
    ("ResistanceBreakSignal", ResistanceBreakSignal()),
    ("PivotPointSignal", PivotPointSignal()),
    ("FibonacciRetraceSignal", FibonacciRetraceSignal()),
    ("RoundNumberSignal", RoundNumberSignal()),
    ("VolatilityRegimeSignal", VolatilityRegimeSignal()),
    ("VIXStyleSignal", VIXStyleSignal()),
    ("RVOLSignal", RVOLSignal()),
    ("VolatilityBreakoutSignal", VolatilityBreakoutSignal()),
    ("TailRiskSignal", TailRiskSignal()),
]


@pytest.mark.parametrize("name,signal", ALL_SIGNALS, ids=[n for n, _ in ALL_SIGNALS])
class TestSignalsMissingColumns:
    
    @pytest.mark.parametrize("missing_col", ['volume', 'open', 'high', 'low', 'close'])
    def test_missing_single_column(self, name, signal, missing_col):
        """Signal should not crash when a single column is missing."""
        mock_ds = MagicMock()
        all_cols = ['open', 'high', 'low', 'close', 'volume']
        present_cols = [c for c in all_cols if c != missing_col]
        mock_ds.get_stock_daily.return_value = _make_ohlcv(columns=present_cols)
        signal._data_source = mock_ds
        
        try:
            result = signal.detect("000001.SZ", end_date="2024-06-15")
            # Should work or return empty gracefully
            assert isinstance(result, pd.DataFrame)
        except KeyError as e:
            pytest.fail(f"{name}+missing '{missing_col}': KeyError {e}")
        except Exception as e:
            pytest.fail(f"{name}+missing '{missing_col}': {type(e).__name__}: {e}")
    
    def test_missing_high_low(self, name, signal):
        """Both high AND low missing."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv(columns=['open', 'close', 'volume'])
        signal._data_source = mock_ds
        
        try:
            result = signal.detect("000001.SZ", end_date="2024-06-15")
            assert isinstance(result, pd.DataFrame)
        except KeyError as e:
            pytest.fail(f"{name}+missing high/low: KeyError {e}")
        except Exception as e:
            pytest.fail(f"{name}+missing high/low: {type(e).__name__}: {e}")
    
    def test_missing_close(self, name, signal):
        """Missing close is the most critical column."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv(columns=['open', 'high', 'low', 'volume'])
        signal._data_source = mock_ds
        
        try:
            result = signal.detect("000001.SZ", end_date="2024-06-15")
            assert isinstance(result, pd.DataFrame)
        except KeyError as e:
            pytest.fail(f"{name}+missing close: KeyError {e}")
        except Exception as e:
            pytest.fail(f"{name}+missing close: {type(e).__name__}: {e}")


class TestFundamentalSignalsMissingData:
    """Test fundamental signals when data source returns empty for non-OHLCV methods."""
    
    @pytest.mark.parametrize("name,signal,empty_method", [
        ("PERatioSignal", PERatioSignal(), "get_valuation"),
        ("PBRatioSignal", PBRatioSignal(), "get_valuation"),
        ("ROEExtremeSignal", ROEExtremeSignal(), "get_finance_indicators"),
        ("PEGSignal", PEGSignal(), "get_finance_indicators"),
        ("EarningsSurpriseSignal", EarningsSurpriseSignal(), "get_analyst_forecast"),
        ("CashFlowQualitySignal", CashFlowQualitySignal(), "get_financial"),
        ("FinancialHealthSignal", FinancialHealthSignal(), "get_financial"),
    ], ids=[n for n, _, _ in [
        ("PERatioSignal", PERatioSignal(), "get_valuation"),
        ("PBRatioSignal", PBRatioSignal(), "get_valuation"),
        ("ROEExtremeSignal", ROEExtremeSignal(), "get_finance_indicators"),
        ("PEGSignal", PEGSignal(), "get_finance_indicators"),
        ("EarningsSurpriseSignal", EarningsSurpriseSignal(), "get_analyst_forecast"),
        ("CashFlowQualitySignal", CashFlowQualitySignal(), "get_financial"),
        ("FinancialHealthSignal", FinancialHealthSignal(), "get_financial"),
    ]])
    def test_empty_fundamental_data(self, name, signal, empty_method):
        """Fundamental signals must handle empty data from their specific data methods."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv()
        # Make the specific method return empty
        getattr(mock_ds, empty_method).return_value = pd.DataFrame()
        # Make other fundamental methods also return empty
        for m in ['get_valuation', 'get_finance_indicators', 'get_financial', 'get_analyst_forecast']:
            if m != empty_method:
                getattr(mock_ds, m).return_value = _make_ohlcv()
        signal._data_source = mock_ds
        
        try:
            result = signal.detect("000001.SZ", end_date="2024-06-15")
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            pytest.fail(f"{name}+empty '{empty_method}': {type(e).__name__}: {e}")
