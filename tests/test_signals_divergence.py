import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from analysis_v2.signals.divergence import MACDDivergenceSignal, RSIDivergenceSignal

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
        {
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=dates,
    )


class TestRSIDivergenceSignal:
    def test_rsi_divergence_attributes(self):
        assert RSIDivergenceSignal.name == "rsi_divergence"
        assert RSIDivergenceSignal.signal_type == "divergence"
        desc = RSIDivergenceSignal.description
        assert any("\u4e00" <= c <= "\u9fff" for c in desc)

    def test_rsi_divergence_detect_schema(self):
        df = _make_ohlcv(n=500)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = RSIDivergenceSignal(window=14, lookback=60, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == EXPECTED_COLS

    def test_rsi_divergence_empty_on_short_data(self):
        df = _make_ohlcv(n=5)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = RSIDivergenceSignal(window=14, lookback=30, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_rsi_divergence_empty_on_no_close(self):
        df = pd.DataFrame(
            {"open": [1, 2, 3]}, index=pd.bdate_range("2023-06-01", periods=3)
        )
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = RSIDivergenceSignal(window=14, lookback=30, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_rsi_divergence_empty_on_empty_df(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        signal = RSIDivergenceSignal(window=14, lookback=30, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_rsi_divergence_strength_in_range(self):
        df = _make_ohlcv(n=500, seed=99)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = RSIDivergenceSignal(window=14, lookback=60, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No divergence signals generated")
        assert result["strength"].between(0, 1).all()

    def test_rsi_divergence_metadata_jsonable(self):
        df = _make_ohlcv(n=500, seed=99)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = RSIDivergenceSignal(window=14, lookback=60, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No divergence signals generated")
        for meta in result["metadata"]:
            assert isinstance(meta, dict)
            json.dumps(meta)

    def test_rsi_divergence_direction_is_buy_or_sell(self):
        df = _make_ohlcv(n=500, seed=99)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = RSIDivergenceSignal(window=14, lookback=60, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No divergence signals generated")
        assert result["direction"].isin({"buy", "sell"}).all()

    def test_rsi_divergence_no_contradiction(self):
        df = _make_ohlcv(n=500, seed=99)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = RSIDivergenceSignal(window=14, lookback=60, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty or len(result) < 2:
            pytest.skip("Not enough signals to check contradiction")
        by_date = result.groupby(result["date"].astype(str))["direction"].apply(set)
        contradictory = by_date[by_date.apply(lambda x: "buy" in x and "sell" in x)]
        assert len(contradictory) == 0, (
            f"buy+sell on same date: {list(contradictory.index)}"
        )


class TestMACDDivergenceSignal:
    def test_macd_divergence_attributes(self):
        assert MACDDivergenceSignal.name == "macd_divergence"
        assert MACDDivergenceSignal.signal_type == "divergence"
        desc = MACDDivergenceSignal.description
        assert any("\u4e00" <= c <= "\u9fff" for c in desc)

    def test_macd_divergence_detect_schema(self):
        df = _make_ohlcv(n=500)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = MACDDivergenceSignal(lookback=60, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == EXPECTED_COLS

    def test_macd_divergence_empty_on_short_data(self):
        df = _make_ohlcv(n=5)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = MACDDivergenceSignal(lookback=30, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_macd_divergence_empty_on_no_close(self):
        df = pd.DataFrame(
            {"open": [1, 2, 3]}, index=pd.bdate_range("2023-06-01", periods=3)
        )
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = MACDDivergenceSignal(lookback=30, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_macd_divergence_empty_on_empty_df(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        signal = MACDDivergenceSignal(lookback=30, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_macd_divergence_strength_in_range(self):
        df = _make_ohlcv(n=500, seed=99)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = MACDDivergenceSignal(lookback=60, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No divergence signals generated")
        assert result["strength"].between(0, 1).all()

    def test_macd_divergence_metadata_jsonable(self):
        df = _make_ohlcv(n=500, seed=99)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = MACDDivergenceSignal(lookback=60, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No divergence signals generated")
        for meta in result["metadata"]:
            assert isinstance(meta, dict)
            json.dumps(meta)

    def test_macd_divergence_direction_is_buy_or_sell(self):
        df = _make_ohlcv(n=500, seed=99)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = MACDDivergenceSignal(lookback=60, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No divergence signals generated")
        assert result["direction"].isin({"buy", "sell"}).all()
