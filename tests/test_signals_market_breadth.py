import json

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock

from analysis_v2.signals import (
    AdvanceDeclineSignal,
    MarketBreadthThrust,
    McClellanOscSignal,
    NewHighLowRatioSignal,
    StocksAboveMASignal,
    TRINSignal,
)
from analysis_v2.signals.market_breadth import _index_components_cache

EXPECTED_COLS = ["date", "type", "direction", "strength", "metadata"]
VALID_DIRECTIONS = {"buy", "sell", "hold"}


def _make_ohlcv(n=200, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2023-06-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame(
        {"open": open_p, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )


def _make_market_spot(n_stocks=100, seed=42):
    rng = np.random.RandomState(seed)
    return pd.DataFrame(
        {
            "change_pct": rng.randn(n_stocks) * 2,
            "volume": rng.randint(100000, 10000000, n_stocks),
        }
    )


def _make_index_df(n=200, seed=42):
    df = _make_ohlcv(n=n, seed=seed)
    df.index.name = "date"
    return df.reset_index()


@pytest.fixture(autouse=True)
def clear_breadth_cache():
    _index_components_cache.clear()


class TestAdvanceDeclineSignal:
    def test_attributes(self):
        s = AdvanceDeclineSignal()
        assert s.name == "adl_divergence"
        assert s.signal_type == "market_breadth"
        assert any("\u4e00" <= c <= "\u9fff" for c in s.description)

    def test_detect_schema(self):
        mock_ds = MagicMock()
        cal = pd.bdate_range("2026-06-01", "2026-07-15")
        mock_ds.get_trading_calendar.return_value = cal
        mock_ds.get_market_spot.return_value = _make_market_spot()
        index_df = _make_index_df(100, seed=99)
        mock_ds.get_index_daily.return_value = index_df
        s = AdvanceDeclineSignal(lookback=30, data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        for col in EXPECTED_COLS:
            assert col in result.columns
        if not result.empty:
            assert result["direction"].isin(VALID_DIRECTIONS).all()

    def test_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_trading_calendar.return_value = None
        s = AdvanceDeclineSignal(data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_metadata_jsonable(self):
        mock_ds = MagicMock()
        cal = pd.bdate_range("2026-06-01", "2026-07-15")
        mock_ds.get_trading_calendar.return_value = cal
        mock_ds.get_market_spot.return_value = _make_market_spot()
        index_df = _make_index_df(100, seed=99)
        mock_ds.get_index_daily.return_value = index_df
        s = AdvanceDeclineSignal(lookback=30, data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        if not result.empty:
            for m in result["metadata"]:
                json.dumps(m)


class TestMcClellanOscSignal:
    def test_attributes(self):
        s = McClellanOscSignal()
        assert s.name == "mcclellan"
        assert s.signal_type == "market_breadth"
        assert any("\u4e00" <= c <= "\u9fff" for c in s.description)

    def test_detect_schema(self):
        mock_ds = MagicMock()
        cal = pd.bdate_range("2026-01-01", "2026-07-15")
        mock_ds.get_trading_calendar.return_value = cal
        mock_ds.get_market_spot.return_value = _make_market_spot()
        s = McClellanOscSignal(ema_fast=5, ema_slow=10, data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        if not result.empty:
            for col in EXPECTED_COLS:
                assert col in result.columns
            assert result["direction"].isin(VALID_DIRECTIONS).all()

    def test_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_trading_calendar.return_value = None
        s = McClellanOscSignal(data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_metadata_jsonable(self):
        mock_ds = MagicMock()
        cal = pd.bdate_range("2026-01-01", "2026-07-15")
        mock_ds.get_trading_calendar.return_value = cal
        mock_ds.get_market_spot.return_value = _make_market_spot()
        s = McClellanOscSignal(ema_fast=5, ema_slow=10, data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        if not result.empty:
            for m in result["metadata"]:
                json.dumps(m)


class TestStocksAboveMASignal:
    def test_attributes(self):
        s = StocksAboveMASignal()
        assert s.name == "above_ma_ratio"
        assert s.signal_type == "market_breadth"
        assert any("\u4e00" <= c <= "\u9fff" for c in s.description)

    def test_detect_schema(self):
        mock_ds = MagicMock()
        mock_ds.get_index_components.return_value = [
            f"600{i:03d}.SH" for i in range(50)
        ]
        stock_df = _make_ohlcv(250, seed=42)
        mock_ds.get_stock_daily.return_value = stock_df
        s = StocksAboveMASignal(ma_list=[20], sample_pct=1.0, data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        for col in EXPECTED_COLS:
            assert col in result.columns
        if not result.empty:
            assert result["direction"].isin(VALID_DIRECTIONS).all()

    def test_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_index_components.return_value = []
        s = StocksAboveMASignal(data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_metadata_jsonable(self):
        mock_ds = MagicMock()
        mock_ds.get_index_components.return_value = [
            f"600{i:03d}.SH" for i in range(50)
        ]
        stock_df = _make_ohlcv(250, seed=42)
        mock_ds.get_stock_daily.return_value = stock_df
        s = StocksAboveMASignal(ma_list=[20], sample_pct=1.0, data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        if not result.empty:
            for m in result["metadata"]:
                json.dumps(m)


class TestNewHighLowRatioSignal:
    def test_attributes(self):
        s = NewHighLowRatioSignal()
        assert s.name == "nhl_ratio"
        assert s.signal_type == "market_breadth"
        assert any("\u4e00" <= c <= "\u9fff" for c in s.description)

    def test_detect_schema(self):
        mock_ds = MagicMock()
        mock_ds.get_index_components.return_value = [
            f"600{i:03d}.SH" for i in range(50)
        ]
        stock_df = _make_ohlcv(100, seed=42)
        mock_ds.get_stock_daily.return_value = stock_df
        s = NewHighLowRatioSignal(window=20, data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        if not result.empty:
            for col in EXPECTED_COLS:
                assert col in result.columns
            assert result["direction"].isin(VALID_DIRECTIONS).all()

    def test_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_index_components.return_value = []
        s = NewHighLowRatioSignal(data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_metadata_jsonable(self):
        mock_ds = MagicMock()
        mock_ds.get_index_components.return_value = [
            f"600{i:03d}.SH" for i in range(50)
        ]
        stock_df = _make_ohlcv(100, seed=42)
        mock_ds.get_stock_daily.return_value = stock_df
        s = NewHighLowRatioSignal(window=20, data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        if not result.empty:
            for m in result["metadata"]:
                json.dumps(m)


class TestMarketBreadthThrust:
    def test_attributes(self):
        s = MarketBreadthThrust()
        assert s.name == "breadth_thrust"
        assert s.signal_type == "market_breadth"
        assert any("\u4e00" <= c <= "\u9fff" for c in s.description)

    def test_detect_schema(self):
        mock_ds = MagicMock()
        cal = pd.DataFrame({"date": pd.bdate_range("2026-06-15", "2026-07-15")})
        mock_ds.get_trading_calendar.return_value = cal
        mock_ds.get_index_components.return_value = [
            f"600{i:03d}.SH" for i in range(30)
        ]
        stock_df = _make_ohlcv(100, seed=42)
        mock_ds.get_stock_daily.return_value = stock_df
        s = MarketBreadthThrust(window=5, from_pct=40, to_pct=60, data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        if not result.empty:
            for col in EXPECTED_COLS:
                assert col in result.columns
            assert result["direction"].isin(VALID_DIRECTIONS).all()

    def test_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_trading_calendar.return_value = None
        s = MarketBreadthThrust(data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_metadata_jsonable(self):
        mock_ds = MagicMock()
        cal = pd.DataFrame({"date": pd.bdate_range("2026-06-15", "2026-07-15")})
        mock_ds.get_trading_calendar.return_value = cal
        mock_ds.get_index_components.return_value = [
            f"600{i:03d}.SH" for i in range(30)
        ]
        stock_df = _make_ohlcv(100, seed=42)
        mock_ds.get_stock_daily.return_value = stock_df
        s = MarketBreadthThrust(window=5, from_pct=40, to_pct=60, data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        if not result.empty:
            for m in result["metadata"]:
                json.dumps(m)


class TestTRINSignal:
    def test_attributes(self):
        s = TRINSignal()
        assert s.name == "trin_arms"
        assert s.signal_type == "market_breadth"
        assert any("\u4e00" <= c <= "\u9fff" for c in s.description)

    def test_detect_schema(self):
        mock_ds = MagicMock()
        cal = pd.DataFrame({"date": pd.bdate_range("2026-06-15", "2026-07-15")})
        mock_ds.get_trading_calendar.return_value = cal
        mock_ds.get_market_spot.return_value = _make_market_spot()
        s = TRINSignal(lookback=10, data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        if not result.empty:
            for col in EXPECTED_COLS:
                assert col in result.columns
            assert result["direction"].isin(VALID_DIRECTIONS).all()

    def test_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_trading_calendar.return_value = None
        s = TRINSignal(data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_metadata_jsonable(self):
        mock_ds = MagicMock()
        cal = pd.DataFrame({"date": pd.bdate_range("2026-06-15", "2026-07-15")})
        mock_ds.get_trading_calendar.return_value = cal
        mock_ds.get_market_spot.return_value = _make_market_spot()
        s = TRINSignal(lookback=10, data_source=mock_ds)
        result = s.detect("000300", end_date="2026-07-15")
        if not result.empty:
            for m in result["metadata"]:
                json.dumps(m)
