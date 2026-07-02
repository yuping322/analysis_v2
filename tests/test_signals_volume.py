from unittest.mock import MagicMock

import json
import numpy as np
import pandas as pd
import pytest

from analysis_v2.signals.volume_signals import (
    AccumDistSignal,
    CMFSignal,
    MFIExtremeSignal,
    OBVDivergenceSignal,
    TurnoverAnomalySignal,
    VolumeClimaxSignal,
    VolumePriceTrendSignal,
    VolumeRatioSignal,
)

EXPECTED_COLS = ["date", "type", "direction", "strength", "metadata"]


def _make_ohlcv(n=200, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2023-06-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame(
        {"open": open_p, "high": high, "low": low,
         "close": close, "volume": volume},
        index=dates,
    )


class TestOBVDivergenceSignal:
    def test_obv_divergence_attributes(self):
        sig = OBVDivergenceSignal()
        assert sig.name == "obv_divergence"
        assert sig.signal_type == "volume_flow"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_obv_divergence_detect_schema(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = OBVDivergenceSignal(window=14, lookback=30)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_obv_divergence_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        sig = OBVDivergenceSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_obv_divergence_metadata_jsonable(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = OBVDivergenceSignal(window=14, lookback=30)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


class TestMFIExtremeSignal:
    def test_mfi_extreme_attributes(self):
        sig = MFIExtremeSignal()
        assert sig.name == "mfi_extreme"
        assert sig.signal_type == "volume_flow"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_mfi_extreme_detect_schema(self):
        df = _make_ohlcv(n=100)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = MFIExtremeSignal(window=14, overbought=80, oversold=20)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_mfi_extreme_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        sig = MFIExtremeSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_mfi_extreme_metadata_jsonable(self):
        df = _make_ohlcv(n=100)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = MFIExtremeSignal(window=14, overbought=80, oversold=20)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


class TestCMFSignal:
    def test_chaikin_mf_attributes(self):
        sig = CMFSignal()
        assert sig.name == "chaikin_mf"
        assert sig.signal_type == "volume_flow"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_chaikin_mf_detect_schema(self):
        df = _make_ohlcv(n=100)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = CMFSignal(window=20, threshold=0.2)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_chaikin_mf_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        sig = CMFSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_chaikin_mf_metadata_jsonable(self):
        df = _make_ohlcv(n=100)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = CMFSignal(window=20, threshold=0.2)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


class TestVolumeClimaxSignal:
    def test_volume_climax_attributes(self):
        sig = VolumeClimaxSignal()
        assert sig.name == "volume_climax"
        assert sig.signal_type == "volume_flow"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_volume_climax_detect_schema(self):
        df = _make_ohlcv(n=100, seed=42)
        df.iloc[60, df.columns.get_loc("volume")] = int(df["volume"].max() * 8)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = VolumeClimaxSignal(window=20, vol_mult=2.0)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_volume_climax_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        sig = VolumeClimaxSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_volume_climax_metadata_jsonable(self):
        df = _make_ohlcv(n=100, seed=42)
        df.iloc[60, df.columns.get_loc("volume")] = int(df["volume"].max() * 8)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = VolumeClimaxSignal(window=20, vol_mult=2.0)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


class TestVolumeRatioSignal:
    def test_volume_ratio_attributes(self):
        sig = VolumeRatioSignal()
        assert sig.name == "volume_ratio"
        assert sig.signal_type == "volume_flow"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_volume_ratio_detect_schema(self):
        df = _make_ohlcv(n=100)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = VolumeRatioSignal(ma_window=5, upper=3.0, lower=0.5)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_volume_ratio_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        sig = VolumeRatioSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_volume_ratio_metadata_jsonable(self):
        df = _make_ohlcv(n=100)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = VolumeRatioSignal(ma_window=5, upper=3.0, lower=0.5)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


class TestTurnoverAnomalySignal:
    def test_turnover_burst_attributes(self):
        sig = TurnoverAnomalySignal()
        assert sig.name == "turnover_burst"
        assert sig.signal_type == "volume_flow"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_turnover_burst_detect_schema(self):
        df = _make_ohlcv(n=100, seed=42)
        df["shares_float"] = 5_000_000_000
        df.iloc[60, df.columns.get_loc("volume")] = 50_000_000
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = TurnoverAnomalySignal(window=20, factor=2.0)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_turnover_burst_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        sig = TurnoverAnomalySignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_turnover_burst_metadata_jsonable(self):
        df = _make_ohlcv(n=100, seed=42)
        df["shares_float"] = 5_000_000_000
        df.iloc[60, df.columns.get_loc("volume")] = 50_000_000
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = TurnoverAnomalySignal(window=20, factor=2.0)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


class TestVolumePriceTrendSignal:
    def test_vpt_signal_attributes(self):
        sig = VolumePriceTrendSignal()
        assert sig.name == "vpt_signal"
        assert sig.signal_type == "volume_flow"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_vpt_signal_detect_schema(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = VolumePriceTrendSignal(ma_window=6)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_vpt_signal_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        sig = VolumePriceTrendSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_vpt_signal_metadata_jsonable(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = VolumePriceTrendSignal(ma_window=6)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


def _make_divergence_data(n=100):
    dates = pd.bdate_range("2023-06-01", periods=n)
    close = np.ones(n) * 100
    close[20:30] = np.linspace(100, 110, 10)
    close[30:35] = np.linspace(110, 98, 5)
    close[35:45] = np.linspace(98, 95, 10)
    close[45:55] = np.linspace(95, 112, 10)
    close[55:60] = np.linspace(112, 100, 5)
    close[60:] = 100
    volume = np.ones(n, dtype=int) * 3_000_000
    volume[22:31] = 10_000_000
    volume[48:56] = 1_000_000
    high = close * 1.015
    low = close * 0.97
    high[30:45] = close[30:45] * 1.03
    low[30:45] = close[30:45] * 0.995
    open_p = close * 0.995
    return pd.DataFrame(
        {"open": open_p, "high": high, "low": low,
         "close": close, "volume": volume},
        index=dates,
    )


class TestAccumDistSignal:
    def test_acc_dist_attributes(self):
        sig = AccumDistSignal()
        assert sig.name == "acc_dist"
        assert sig.signal_type == "volume_flow"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_acc_dist_detect_schema(self):
        df = _make_divergence_data(n=100)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = AccumDistSignal(lookback=30)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_acc_dist_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        sig = AccumDistSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_acc_dist_metadata_jsonable(self):
        df = _make_divergence_data(n=100)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = AccumDistSignal(lookback=30)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])
