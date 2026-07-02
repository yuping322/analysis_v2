import json

import numpy as np
import pandas as pd
from unittest.mock import MagicMock

from analysis_v2.signals import (
    BetaHedgeSignal,
    PairsCointegrationSignal,
    RatioSpreadSignal,
    SectorHedgeSignal,
    SpreadMeanReversionSignal,
)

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


class TestPairsCointegrationSignal:
    def test_attributes(self):
        s = PairsCointegrationSignal(leg2_symbol="000002.SZ")
        assert s.name == "pairs_coint"
        assert s.signal_type == "hedging"
        assert any("\u4e00" <= c <= "\u9fff" for c in s.description)

    def test_detect_schema(self):
        mock_ds = MagicMock()
        df = _make_ohlcv(100, seed=42)
        mock_ds.get_stock_daily.return_value = df
        s = PairsCointegrationSignal(leg2_symbol="000002.SZ", data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        for col in EXPECTED_COLS:
            assert col in result.columns
        if not result.empty:
            assert result["direction"].isin(VALID_DIRECTIONS).all()

    def test_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        s = PairsCointegrationSignal(leg2_symbol="000002.SZ", data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_empty_on_no_leg2(self):
        s = PairsCointegrationSignal(leg2_symbol=None)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_metadata_jsonable(self):
        mock_ds = MagicMock()
        df = _make_ohlcv(100, seed=42)
        mock_ds.get_stock_daily.return_value = df
        s = PairsCointegrationSignal(leg2_symbol="000002.SZ", data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        if not result.empty:
            for m in result["metadata"]:
                json.dumps(m)


class TestSpreadMeanReversionSignal:
    def test_attributes(self):
        s = SpreadMeanReversionSignal(leg2_symbol="000002.SZ")
        assert s.name == "spread_mr"
        assert s.signal_type == "hedging"
        assert any("\u4e00" <= c <= "\u9fff" for c in s.description)

    def test_detect_schema(self):
        mock_ds = MagicMock()
        df = _make_ohlcv(100, seed=42)
        mock_ds.get_stock_daily.return_value = df
        s = SpreadMeanReversionSignal(leg2_symbol="000002.SZ", data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        for col in EXPECTED_COLS:
            assert col in result.columns
        if not result.empty:
            assert result["direction"].isin(VALID_DIRECTIONS).all()

    def test_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        s = SpreadMeanReversionSignal(leg2_symbol="000002.SZ", data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_empty_on_no_leg2(self):
        s = SpreadMeanReversionSignal(leg2_symbol=None)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_metadata_jsonable(self):
        mock_ds = MagicMock()
        df = _make_ohlcv(100, seed=42)
        mock_ds.get_stock_daily.return_value = df
        s = SpreadMeanReversionSignal(leg2_symbol="000002.SZ", data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        if not result.empty:
            for m in result["metadata"]:
                json.dumps(m)


class TestRatioSpreadSignal:
    def test_attributes(self):
        s = RatioSpreadSignal(leg2_symbol="000002.SZ")
        assert s.name == "ratio_spread"
        assert s.signal_type == "hedging"
        assert any("\u4e00" <= c <= "\u9fff" for c in s.description)

    def test_detect_schema(self):
        mock_ds = MagicMock()
        df = _make_ohlcv(100, seed=42)
        mock_ds.get_stock_daily.return_value = df
        s = RatioSpreadSignal(leg2_symbol="000002.SZ", data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        for col in EXPECTED_COLS:
            assert col in result.columns
        if not result.empty:
            assert result["direction"].isin(VALID_DIRECTIONS).all()

    def test_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        s = RatioSpreadSignal(leg2_symbol="000002.SZ", data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_empty_on_no_leg2(self):
        s = RatioSpreadSignal(leg2_symbol=None)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_metadata_jsonable(self):
        mock_ds = MagicMock()
        df = _make_ohlcv(100, seed=42)
        mock_ds.get_stock_daily.return_value = df
        s = RatioSpreadSignal(leg2_symbol="000002.SZ", data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        if not result.empty:
            for m in result["metadata"]:
                json.dumps(m)


class TestSectorHedgeSignal:
    def test_attributes(self):
        s = SectorHedgeSignal()
        assert s.name == "sector_hedge"
        assert s.signal_type == "hedging"
        assert any("\u4e00" <= c <= "\u9fff" for c in s.description)

    def test_detect_schema(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_info.return_value = {"industry": "bank"}
        df = _make_ohlcv(40, seed=42)
        mock_ds.get_stock_daily.return_value = df
        mock_ds.get_industry_daily.return_value = df
        s = SectorHedgeSignal(data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        for col in EXPECTED_COLS:
            assert col in result.columns
        if not result.empty:
            assert result["direction"].isin(VALID_DIRECTIONS).all()

    def test_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_info.return_value = {"industry": "bank"}
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        s = SectorHedgeSignal(data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_empty_on_no_industry(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_info.return_value = {}
        s = SectorHedgeSignal(data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_metadata_jsonable(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_info.return_value = {"industry": "bank"}
        df = _make_ohlcv(40, seed=42)
        mock_ds.get_stock_daily.return_value = df
        mock_ds.get_industry_daily.return_value = df
        s = SectorHedgeSignal(data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        if not result.empty:
            for m in result["metadata"]:
                json.dumps(m)


class TestBetaHedgeSignal:
    def test_attributes(self):
        s = BetaHedgeSignal()
        assert s.name == "beta_hedge"
        assert s.signal_type == "hedging"
        assert any("\u4e00" <= c <= "\u9fff" for c in s.description)

    def test_detect_schema(self):
        mock_ds = MagicMock()
        df = _make_ohlcv(100, seed=42)
        mock_ds.get_stock_daily.return_value = df
        mock_ds.get_index_daily.return_value = df
        s = BetaHedgeSignal(data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        for col in EXPECTED_COLS:
            assert col in result.columns
        if not result.empty:
            assert result["direction"].isin(VALID_DIRECTIONS).all()

    def test_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        mock_ds.get_index_daily.return_value = pd.DataFrame()
        s = BetaHedgeSignal(data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_metadata_jsonable(self):
        mock_ds = MagicMock()
        df = _make_ohlcv(100, seed=42)
        mock_ds.get_stock_daily.return_value = df
        mock_ds.get_index_daily.return_value = df
        s = BetaHedgeSignal(data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        if not result.empty:
            for m in result["metadata"]:
                json.dumps(m)
