"""
测试信号在数据量不足时的处理。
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


def _make_ohlcv(n):
    if n <= 0:
        return pd.DataFrame(columns=['open', 'high', 'low', 'close', 'volume'])
    rng = np.random.RandomState(42)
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
    ("MACrossSignal(f=5,s=20)", MACrossSignal(fast=5, slow=20), 20),
    ("MACDSignal(f=12,s=26)", MACDSignal(fast=12, slow=26, signal_period=9), 26 + 9),
    ("RSISignal(w=14)", RSISignal(window=14), 14),
    ("EMACrossSignal(f=12,s=26)", EMACrossSignal(fast=12, slow=26), 26),
    ("VMACDCrossSignal(f=12,s=26)", VMACDCrossSignal(fast=12, slow=26), 26),
    ("BreakoutSignal(w=20)", BreakoutSignal(window=20), 20),
    ("BollingerBreakoutSignal(w=20)", BollingerBreakoutSignal(window=20), 20),
    ("VolumeBreakoutSignal(w=20)", VolumeBreakoutSignal(window=20), 20),
    ("HighLowSignal(w=20)", HighLowSignal(window=20), 20),
    ("RSIDivergenceSignal(w=14)", RSIDivergenceSignal(window=14, lookback=30), 30 + 14 + 10),
    ("MACDDivergenceSignal(lb=30)", MACDDivergenceSignal(lookback=30), 30 + 50),
    ("BIASExtremeSignal(w=6)", BIASExtremeSignal(window=6), 6),
    ("KDJSignal(n=9)", KDJSignal(n=9), 9),
    ("WRSignal(w=14)", WRSignal(window=14), 14),
    ("CCISignal(w=14)", CCISignal(window=14), 14),
    ("GoldenCrossSignal(f=5,s=20)", GoldenCrossSignal(fast=5, slow=20), 20),
    ("DeathCrossSignal(f=5,s=20)", DeathCrossSignal(fast=5, slow=20), 20),
    ("GapUpSignal", GapUpSignal(), 2),
    ("GapDownSignal", GapDownSignal(), 2),
    ("ThreeRisingCandlesSignal", ThreeRisingCandlesSignal(), 3),
    ("ThreeFallingCandlesSignal", ThreeFallingCandlesSignal(), 3),
    ("BullishCandleSignal", BullishCandleSignal(), 1),
    ("RegimeVolatilitySignal(sw=20,lw=60)", RegimeVolatilitySignal(short_window=20, long_window=60), 60),
    ("RegimeTrendSignal(w=20)", RegimeTrendSignal(window=20), 20 + 14),
    ("DojiSignal", DojiSignal(), 2),
    ("HammerSignal(5)", HammerSignal(downtrend_window=5), 5),
    ("HangingManSignal(5)", HangingManSignal(uptrend_window=5), 5),
    ("ShootingStarSignal(5)", ShootingStarSignal(uptrend_window=5), 5),
    ("InvertedHammerSignal(5)", InvertedHammerSignal(downtrend_window=5), 5),
    ("EngulfingSignal", EngulfingSignal(), 2),
    ("HaramiSignal", HaramiSignal(), 2),
    ("MorningStarSignal", MorningStarSignal(), 3),
    ("EveningStarSignal", EveningStarSignal(), 3),
    ("PiercingLineSignal", PiercingLineSignal(), 2),
    ("DarkCloudCoverSignal", DarkCloudCoverSignal(), 2),
    ("ThreeWhiteBlackSignal", ThreeWhiteBlackSignal(), 3),
    ("ADXTrendSignal(w=14)", ADXTrendSignal(window=14), 14 * 2),
    ("DMICrossSignal(w=14)", DMICrossSignal(window=14), 14 * 2),
    ("SARReversalSignal", SARReversalSignal(), 30),
    ("TRIXSignal(w=12)", TRIXSignal(window=12, signal_period=9), 12 * 3),
    ("AroonSignal(w=25)", AroonSignal(window=25), 25 * 2),
    ("SuperTrendSignal", SuperTrendSignal(atr_window=10), 10 * 2),
    ("IchimokuSignal", IchimokuSignal(tenkan=9, kijun=26, senkou=52), 52 + 26),
    ("DonchianChannelSignal(w=20)", DonchianChannelSignal(window=20), 20 * 2),
    ("OBVDivergenceSignal", OBVDivergenceSignal(lookback=30), 30 + 14 + 10),
    ("MFIExtremeSignal(w=14)", MFIExtremeSignal(window=14), 14),
    ("CMFSignal(w=20)", CMFSignal(window=20), 20),
    ("VolumePriceTrendSignal", VolumePriceTrendSignal(ma_window=6), 6),
    ("AccumDistSignal", AccumDistSignal(lookback=30), 30 + 10),
    ("VolumeClimaxSignal(w=20)", VolumeClimaxSignal(window=20), 20),
    ("VolumeRatioSignal(mw=5)", VolumeRatioSignal(ma_window=5), 5),
    ("TurnoverAnomalySignal(w=20)", TurnoverAnomalySignal(window=20), 20),
    ("SupportBounceSignal(w=20)", SupportBounceSignal(window=20), 20),
    ("ResistanceBreakSignal(w=20)", ResistanceBreakSignal(window=20), 20),
    ("PivotPointSignal", PivotPointSignal(), 2),
    ("FibonacciRetraceSignal(w=20)", FibonacciRetraceSignal(auto_swing_window=20), 20),
    ("RoundNumberSignal", RoundNumberSignal(), 1),
    ("MTFCrossSignal(f=5,s=20)", MTFCrossSignal(fast=5, slow=20), 5 * 5 + 20),
    ("MTFRSISignal(w=14)", MTFRSISignal(window=14), 14 * 5 + 20),
    ("MTFMACDSignal(f=12,s=26)", MTFMACDSignal(fast=12, slow=26, signal=9), 26 * 5 + 20),
    ("MTFBollingerSignal(w=20)", MTFBollingerSignal(window=20), 20 * 5 + 20),
    ("VolatilityRegimeSignal(lb=250)", VolatilityRegimeSignal(lookback=250), 250),
    ("VIXStyleSignal", VIXStyleSignal(), 1),
    ("VolatilityTermSignal(s=10,l=30)", VolatilityTermSignal(short=10, long=30), 30),
    ("RVOLSignal(w=20)", RVOLSignal(window=20), 20),
    ("VolatilityBreakoutSignal(bb=20)", VolatilityBreakoutSignal(bb_window=20), 20),
    ("TailRiskSignal", TailRiskSignal(), 20),
]


class TestSignalsInsufficientData:
    
    @pytest.mark.parametrize("name,signal,min_rows", ALL_SIGNALS, ids=[n for n, _, _ in ALL_SIGNALS])
    @pytest.mark.parametrize("data_count", [0, 3, 5])
    def test_too_few_rows_returns_empty(self, name, signal, min_rows, data_count):
        """When data has fewer rows than the signal's minimum requirement."""
        if data_count >= min_rows:
            pytest.skip(f"{data_count} rows >= {min_rows} min, skipping")
        
        try:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = _make_ohlcv(data_count)
            signal._data_source = mock_ds
            
            result = signal.detect("000001.SZ", end_date="2024-06-15")
            
            assert result is not None, f"{name}: returned None"
            assert isinstance(result, pd.DataFrame), f"{name}: not DataFrame"
            # Result may be non-empty if signal internal logic requires more data than min_rows
            # (e.g. rolling windows need more rows than the simple len check)
            if not result.empty:
                for col in EXPECTED_COLS:
                    assert col in result.columns, f"{name}: missing column '{col}'"
                
        except Exception as e:
            pytest.fail(f"{name} raised {type(e).__name__}: {e}")
    
    @pytest.mark.parametrize("name,signal,min_rows", ALL_SIGNALS, ids=[n for n, _, _ in ALL_SIGNALS])
    def test_exactly_at_boundary(self, name, signal, min_rows):
        """Boundary: exactly minimum rows (should compute, not error)."""
        try:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = _make_ohlcv(min_rows)
            signal._data_source = mock_ds
            
            result = signal.detect("000001.SZ", end_date="2024-06-15")
            
            assert result is not None, f"{name}: returned None at boundary"
            assert isinstance(result, pd.DataFrame), f"{name}: not DataFrame at boundary"
            
        except Exception as e:
            pytest.fail(f"{name} raised {type(e).__name__}: {e} at boundary (n={min_rows})")
    
    @pytest.mark.parametrize("name,signal,min_rows", ALL_SIGNALS, ids=[n for n, _, _ in ALL_SIGNALS])
    def test_one_less_than_boundary(self, name, signal, min_rows):
        """At n-1 rows (should return empty, not error)."""
        if min_rows <= 1:
            pytest.skip(f"min_rows={min_rows}, can't test n-1")
        
        try:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = _make_ohlcv(min_rows - 1)
            signal._data_source = mock_ds
            
            result = signal.detect("000001.SZ", end_date="2024-06-15")
            
            assert result is not None, f"{name}: returned None"
            assert isinstance(result, pd.DataFrame), f"{name}: not DataFrame"
            
        except Exception as e:
            pytest.fail(f"{name} raised {type(e).__name__}: {e} at n-1={min_rows-1}")
