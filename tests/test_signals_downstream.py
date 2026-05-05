"""
测试信号输出DataFrame的下游可用性。
"""
import pytest
import pandas as pd
import numpy as np
import json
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
    MorningStarSignal, EveningStarSignal,
    ADXTrendSignal, DMICrossSignal, SuperTrendSignal,
    DonchianChannelSignal,
    OBVDivergenceSignal, MFIExtremeSignal, CMFSignal,
    VolumeClimaxSignal, VolumeRatioSignal,
    SupportBounceSignal, ResistanceBreakSignal,
    VolatilityRegimeSignal, VolatilityBreakoutSignal, RVOLSignal,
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
    ("MACross", MACrossSignal(fast=5, slow=20)),
    ("MACD", MACDSignal(fast=12, slow=26, signal_period=9)),
    ("RSI", RSISignal(window=14)),
    ("EMACross", EMACrossSignal(fast=12, slow=26)),
    ("Breakout", BreakoutSignal(window=20)),
    ("BollBreakout", BollingerBreakoutSignal(window=20)),
    ("VolBreakout", VolumeBreakoutSignal(window=20)),
    ("HighLow", HighLowSignal(window=20)),
    ("RSI_Div", RSIDivergenceSignal()),
    ("BIAS", BIASExtremeSignal()),
    ("KDJ", KDJSignal()),
    ("WR", WRSignal()),
    ("CCI", CCISignal()),
    ("GoldenCross", GoldenCrossSignal()),
    ("GapUp", GapUpSignal()),
    ("GapDown", GapDownSignal()),
    ("3Rising", ThreeRisingCandlesSignal()),
    ("BullCandle", BullishCandleSignal()),
    ("RegimeVol", RegimeVolatilitySignal()),
    ("RegimeTrend", RegimeTrendSignal()),
    ("Doji", DojiSignal()),
    ("Hammer", HammerSignal()),
    ("Engulf", EngulfingSignal()),
    ("ADX", ADXTrendSignal()),
    ("DMI", DMICrossSignal()),
    ("SuperTrend", SuperTrendSignal()),
    ("Donchian", DonchianChannelSignal(window=20)),
    ("OBV_Div", OBVDivergenceSignal()),
    ("MFI", MFIExtremeSignal()),
    ("CMF", CMFSignal()),
    ("VolClimax", VolumeClimaxSignal()),
    ("VolRatio", VolumeRatioSignal()),
    ("Support", SupportBounceSignal()),
    ("Resistance", ResistanceBreakSignal()),
    ("VolRegime", VolatilityRegimeSignal()),
    ("VolBreakout", VolatilityBreakoutSignal()),
    ("RVOL", RVOLSignal()),
]


class TestDownstreamUsability:

    def test_column_dtypes(self):
        for name, sig in ALL_SIGNALS:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = _make_ohlcv(n=200)
            sig._data_source = mock_ds
            result = sig.detect("000001.SZ", end_date="2024-06-15")
            if not result.empty:
                assert np.issubdtype(result['date'].dtype, np.datetime64), \
                    f"{name}: date dtype {result['date'].dtype}"
                assert result['strength'].dtype == np.float64, \
                    f"{name}: strength dtype {result['strength'].dtype}"
                assert result['direction'].dtype == object or str(result['direction'].dtype) == 'str', \
                    f"{name}: direction dtype {result['direction'].dtype}"
                assert result['type'].dtype == object or str(result['type'].dtype) == 'str', \
                    f"{name}: type dtype {result['type'].dtype}"
                assert result['metadata'].dtype == object or str(result['metadata'].dtype) == 'str', \
                    f"{name}: metadata dtype {result['metadata'].dtype}"

    def test_concat(self):
        df = _make_ohlcv(n=200)
        mock1, mock2 = MagicMock(), MagicMock()
        mock1.get_stock_daily.return_value = df
        mock2.get_stock_daily.return_value = df
        s1 = MACrossSignal(fast=5, slow=20, data_source=mock1)
        s2 = RSISignal(window=14, data_source=mock2)
        r1 = s1.detect("000001.SZ", end_date="2024-06-15")
        r2 = s2.detect("000001.SZ", end_date="2024-06-15")
        combined = pd.concat([r1, r2], ignore_index=True)
        assert isinstance(combined, pd.DataFrame)
        assert list(combined.columns) == EXPECTED_COLS

    def test_groupby_operations(self):
        for name, sig in ALL_SIGNALS[:10]:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = _make_ohlcv(n=200)
            sig._data_source = mock_ds
            result = sig.detect("000001.SZ", end_date="2024-06-15")
            if not result.empty:
                gb_dir = result.groupby('direction')
                assert gb_dir.ngroups >= 1
                gb_type = result.groupby('type')
                assert gb_type.ngroups >= 1

    def test_set_index(self):
        for name, sig in ALL_SIGNALS[:10]:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = _make_ohlcv(n=200)
            sig._data_source = mock_ds
            result = sig.detect("000001.SZ", end_date="2024-06-15")
            if not result.empty:
                indexed = result.set_index('date')
                assert isinstance(indexed, pd.DataFrame)
                assert indexed.index.name == 'date'

    def test_sort_values(self):
        for name, sig in ALL_SIGNALS[:10]:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = _make_ohlcv(n=200)
            sig._data_source = mock_ds
            result = sig.detect("000001.SZ", end_date="2024-06-15")
            if not result.empty and len(result) >= 3:
                sorted_asc = result.sort_values('strength', ascending=True)
                assert sorted_asc['strength'].is_monotonic_increasing
                sorted_desc = result.sort_values('strength', ascending=False)
                assert sorted_desc['strength'].is_monotonic_decreasing

    def test_filter_by_strength(self):
        for name, sig in ALL_SIGNALS[:10]:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = _make_ohlcv(n=200)
            sig._data_source = mock_ds
            result = sig.detect("000001.SZ", end_date="2024-06-15")
            if not result.empty:
                strong = result[result['strength'] > 0.5]
                assert isinstance(strong, pd.DataFrame)
                if not strong.empty:
                    assert (strong['strength'] > 0.5).all()

    def test_to_dict_json_serializable(self):
        for name, sig in ALL_SIGNALS[:10]:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = _make_ohlcv(n=200)
            sig._data_source = mock_ds
            result = sig.detect("000001.SZ", end_date="2024-06-15")
            if not result.empty:
                records = result.to_dict('records')
                json_str = json.dumps(records, default=str)
                parsed = json.loads(json_str)
                assert len(parsed) == len(records)

    def test_column_names_are_strings(self):
        for name, sig in ALL_SIGNALS:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = _make_ohlcv(n=200)
            sig._data_source = mock_ds
            result = sig.detect("000001.SZ", end_date="2024-06-15")
            for col in result.columns:
                assert isinstance(col, str), f"{name}: column '{col}' is {type(col)}"

    def test_reset_index(self):
        for name, sig in ALL_SIGNALS[:10]:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = _make_ohlcv(n=200)
            sig._data_source = mock_ds
            result = sig.detect("000001.SZ", end_date="2024-06-15")
            if not result.empty:
                reset = result.reset_index(drop=True)
                assert isinstance(reset, pd.DataFrame)
                assert list(reset.columns) == EXPECTED_COLS
