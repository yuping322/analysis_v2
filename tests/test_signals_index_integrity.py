"""
测试信号结果 DataFrame 索引类型。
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
    DojiSignal, HammerSignal, EngulfingSignal,
    MorningStarSignal, EveningStarSignal, PiercingLineSignal,
    ADXTrendSignal, DMICrossSignal, SARReversalSignal, TRIXSignal,
    AroonSignal, SuperTrendSignal, IchimokuSignal, DonchianChannelSignal,
    OBVDivergenceSignal, MFIExtremeSignal, CMFSignal,
    VolumePriceTrendSignal, VolumeClimaxSignal, VolumeRatioSignal,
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
    MACrossSignal(fast=5, slow=20), MACDSignal(fast=12, slow=26, signal_period=9),
    RSISignal(window=14), EMACrossSignal(fast=12, slow=26),
    BreakoutSignal(window=20), BollingerBreakoutSignal(window=20),
    VolumeBreakoutSignal(window=20), HighLowSignal(window=20),
    RSIDivergenceSignal(), MACDDivergenceSignal(),
    BIASExtremeSignal(), KDJSignal(), WRSignal(), CCISignal(),
    GoldenCrossSignal(), DeathCrossSignal(), GapUpSignal(), GapDownSignal(),
    ThreeRisingCandlesSignal(), ThreeFallingCandlesSignal(), BullishCandleSignal(),
    RegimeVolatilitySignal(), RegimeTrendSignal(),
    DojiSignal(), HammerSignal(), EngulfingSignal(),
    MorningStarSignal(), EveningStarSignal(),
    ADXTrendSignal(), DMICrossSignal(), SARReversalSignal(),
    SuperTrendSignal(), DonchianChannelSignal(window=20),
    OBVDivergenceSignal(), MFIExtremeSignal(), CMFSignal(),
    VolumePriceTrendSignal(), VolumeClimaxSignal(), VolumeRatioSignal(),
    SupportBounceSignal(), ResistanceBreakSignal(),
    VolatilityRegimeSignal(), VolatilityBreakoutSignal(),
    RVOLSignal(),
]


class TestIndexIntegrity:

    def test_index_is_rangeindex(self):
        df = _make_ohlcv()
        for sig in ALL_SIGNALS:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df
            sig._data_source = mock_ds
            try:
                result = sig.detect("000001.SZ", end_date="2024-08-15")
                assert isinstance(result, pd.DataFrame)
                if not result.empty:
                    assert isinstance(result.index, pd.RangeIndex), \
                        f"{sig.name}: index is {type(result.index).__name__}, not RangeIndex"
            except Exception as e:
                pytest.fail(f"{sig.name} crashed: {type(e).__name__}: {e}")

    def test_date_is_column_not_index(self):
        df = _make_ohlcv()
        for sig in ALL_SIGNALS:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df
            sig._data_source = mock_ds
            try:
                result = sig.detect("000001.SZ", end_date="2024-08-15")
                assert isinstance(result, pd.DataFrame)
                if not result.empty:
                    assert 'date' in result.columns, \
                        f"{sig.name}: 'date' is not a column"
                    assert result.index.name != 'date', \
                        f"{sig.name}: index name is 'date' instead of column"
            except Exception as e:
                pytest.fail(f"{sig.name} crashed: {type(e).__name__}: {e}")

    def test_index_name_is_none(self):
        df = _make_ohlcv()
        for sig in ALL_SIGNALS:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df
            sig._data_source = mock_ds
            try:
                result = sig.detect("000001.SZ", end_date="2024-08-15")
                assert isinstance(result, pd.DataFrame)
                if not result.empty:
                    assert result.index.name is None, \
                        f"{sig.name}: index name is '{result.index.name}', expected None"
            except Exception as e:
                pytest.fail(f"{sig.name} crashed: {type(e).__name__}: {e}")

    def test_reset_index_preserves_columns(self):
        df = _make_ohlcv()
        for sig in ALL_SIGNALS:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df
            sig._data_source = mock_ds
            try:
                result = sig.detect("000001.SZ", end_date="2024-08-15")
                if not result.empty:
                    reset = result.reset_index(drop=True)
                    assert list(reset.columns) == EXPECTED_COLS, \
                        f"{sig.name}: reset_index changed columns: {list(reset.columns)}"
                    assert len(reset) == len(result), \
                        f"{sig.name}: reset_index changed row count"
            except Exception as e:
                pytest.fail(f"{sig.name} crashed: {type(e).__name__}: {e}")

    def test_empty_result_has_correct_columns(self):
        """Even empty results should have the standard columns and RangeIndex."""
        for sig in ALL_SIGNALS[:10]:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = pd.DataFrame()
            sig._data_source = mock_ds
            try:
                result = sig.detect("000001.SZ", end_date="2024-08-15")
                assert isinstance(result, pd.DataFrame)
                assert list(result.columns) == EXPECTED_COLS, \
                    f"{sig.name}: empty result columns: {list(result.columns)}"
            except Exception as e:
                pytest.fail(f"{sig.name} crashed: {type(e).__name__}: {e}")
