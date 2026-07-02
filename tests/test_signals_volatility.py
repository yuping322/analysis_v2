from unittest.mock import MagicMock

import json
import numpy as np
import pandas as pd
import pytest

from analysis_v2.signals.volatility_signals import (
    RVOLSignal,
    TailRiskSignal,
    VIXStyleSignal,
    VolatilityBreakoutSignal,
    VolatilityRegimeSignal,
    VolatilityTermSignal,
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


def _make_market_spot():
    rng = np.random.RandomState(42)
    n = 100
    change_pct = rng.randn(n) * 1.5
    change_pct[:8] = -10.0
    return pd.DataFrame({"change_pct": change_pct})


def _make_tail_data(n=200):
    dates = pd.bdate_range("2023-06-01", periods=n)
    rng = np.random.RandomState(42)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.008))
    close[120] = close[119] * 0.9
    high = close * (1 + rng.rand(n) * 0.02)
    low = close * (1 - rng.rand(n) * 0.02)
    open_p = close * (1 + rng.randn(n) * 0.005)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame(
        {"open": open_p, "high": high, "low": low,
         "close": close, "volume": volume},
        index=dates,
    )


class TestVolatilityRegimeSignal:
    def test_vol_regime_attributes(self):
        sig = VolatilityRegimeSignal()
        assert sig.name == "vol_regime"
        assert sig.signal_type == "volatility"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_vol_regime_detect_schema(self):
        df = _make_ohlcv(n=300)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = VolatilityRegimeSignal(lookback=250, window=20)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_vol_regime_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        sig = VolatilityRegimeSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_vol_regime_metadata_jsonable(self):
        df = _make_ohlcv(n=300)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = VolatilityRegimeSignal(lookback=250, window=20)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


class TestVIXStyleSignal:
    def test_fear_index_attributes(self):
        sig = VIXStyleSignal()
        assert sig.name == "fear_index"
        assert sig.signal_type == "volatility"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_fear_index_detect_schema(self):
        spot = _make_market_spot()
        mock_ds = MagicMock()
        mock_ds.get_market_spot.return_value = spot
        sig = VIXStyleSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_fear_index_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_market_spot.return_value = pd.DataFrame()
        sig = VIXStyleSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_fear_index_empty_on_none_spot(self):
        mock_ds = MagicMock()
        mock_ds.get_market_spot.return_value = None
        sig = VIXStyleSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_fear_index_metadata_jsonable(self):
        spot = _make_market_spot()
        mock_ds = MagicMock()
        mock_ds.get_market_spot.return_value = spot
        sig = VIXStyleSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


class TestVolatilityTermSignal:
    def test_vol_term_attributes(self):
        sig = VolatilityTermSignal()
        assert sig.name == "vol_term"
        assert sig.signal_type == "volatility"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_vol_term_detect_schema(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = VolatilityTermSignal(short=10, long=30)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_vol_term_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        sig = VolatilityTermSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_vol_term_metadata_jsonable(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = VolatilityTermSignal(short=10, long=30)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


def _make_squeeze_data(n=200, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2023-06-01", periods=n)
    vol_scale = np.linspace(0.04, 0.002, n)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * vol_scale))
    high = close * (1 + np.abs(rng.randn(n)) * vol_scale)
    low = close * (1 - np.abs(rng.randn(n)) * vol_scale)
    open_p = close * (1 + rng.randn(n) * 0.005)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame(
        {"open": open_p, "high": high, "low": low,
         "close": close, "volume": volume},
        index=dates,
    )


class TestVolatilityBreakoutSignal:
    def test_vol_breakout_attributes(self):
        sig = VolatilityBreakoutSignal()
        assert sig.name == "vol_breakout"
        assert sig.signal_type == "volatility"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_vol_breakout_detect_schema(self):
        df = _make_squeeze_data(n=200, seed=42)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = VolatilityBreakoutSignal(bb_window=10, squeeze_window=10, num_std=1.5)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_vol_breakout_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        sig = VolatilityBreakoutSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_vol_breakout_metadata_jsonable(self):
        df = _make_squeeze_data(n=200, seed=42)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = VolatilityBreakoutSignal(bb_window=10, squeeze_window=10, num_std=1.5)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


class TestTailRiskSignal:
    def test_tail_risk_attributes(self):
        sig = TailRiskSignal()
        assert sig.name == "tail_risk"
        assert sig.signal_type == "volatility"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_tail_risk_detect_schema(self):
        df = _make_tail_data(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = TailRiskSignal(std_mult=3.0, reversal_lookback=5)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_tail_risk_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        sig = TailRiskSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_tail_risk_metadata_jsonable(self):
        df = _make_tail_data(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = TailRiskSignal(std_mult=3.0, reversal_lookback=5)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


class TestRVOLSignal:
    def test_relative_vol_attributes(self):
        sig = RVOLSignal()
        assert sig.name == "relative_vol"
        assert sig.signal_type == "volatility"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_relative_vol_detect_schema(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = RVOLSignal(window=20, mult=2.0)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_relative_vol_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        sig = RVOLSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_relative_vol_metadata_jsonable(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        sig = RVOLSignal(window=20, mult=2.0)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])
