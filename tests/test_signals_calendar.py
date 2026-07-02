import json

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock

from analysis_v2.signals import (
    ExpirationDaySignal,
    MonthEffectSignal,
    PreHolidaySignal,
    SeasonalPatternSignal,
    WeekdayEffectSignal,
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


class TestMonthEffectSignal:
    def test_attributes(self):
        s = MonthEffectSignal()
        assert s.name == "month_effect"
        assert s.signal_type == "calendar"
        assert any("\u4e00" <= c <= "\u9fff" for c in s.description)

    def test_detect_schema(self):
        mock_ds = MagicMock()
        cal = pd.bdate_range("2026-06-01", "2026-08-31")
        mock_ds.get_trading_calendar.return_value = cal
        s = MonthEffectSignal(data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        for col in EXPECTED_COLS:
            assert col in result.columns
        if not result.empty:
            assert result["direction"].isin(VALID_DIRECTIONS).all()

    def test_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_trading_calendar.return_value = None
        s = MonthEffectSignal(data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_metadata_jsonable(self):
        mock_ds = MagicMock()
        cal = pd.bdate_range("2026-06-01", "2026-08-31")
        mock_ds.get_trading_calendar.return_value = cal
        s = MonthEffectSignal(data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        if not result.empty:
            for m in result["metadata"]:
                json.dumps(m)


class TestWeekdayEffectSignal:
    def test_attributes(self):
        s = WeekdayEffectSignal()
        assert s.name == "weekday_effect"
        assert s.signal_type == "calendar"
        assert any("\u4e00" <= c <= "\u9fff" for c in s.description)

    def test_detect_schema(self):
        s = WeekdayEffectSignal()
        result = s.detect("000001.SZ", end_date="2026-07-06")
        for col in EXPECTED_COLS:
            assert col in result.columns
        assert result["direction"].isin(VALID_DIRECTIONS).all()

    def test_empty_on_short_data(self):
        s = WeekdayEffectSignal()
        result = s.detect("000001.SZ", end_date="2026-07-07")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_metadata_jsonable(self):
        s = WeekdayEffectSignal()
        result = s.detect("000001.SZ", end_date="2026-07-06")
        if not result.empty:
            for m in result["metadata"]:
                json.dumps(m)


class TestPreHolidaySignal:
    def test_attributes(self):
        s = PreHolidaySignal()
        assert s.name == "pre_holiday"
        assert s.signal_type == "calendar"
        assert any("\u4e00" <= c <= "\u9fff" for c in s.description)

    def test_detect_schema(self):
        mock_ds = MagicMock()
        cal = pd.bdate_range("2026-01-01", "2026-12-31")
        mock_ds.get_trading_calendar.return_value = cal
        s = PreHolidaySignal(data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-09-01")
        for col in EXPECTED_COLS:
            assert col in result.columns
        if not result.empty:
            assert result["direction"].isin(VALID_DIRECTIONS).all()

    def test_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_trading_calendar.return_value = None
        s = PreHolidaySignal(data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-09-01")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_metadata_jsonable(self):
        mock_ds = MagicMock()
        cal = pd.bdate_range("2026-01-01", "2026-12-31")
        mock_ds.get_trading_calendar.return_value = cal
        s = PreHolidaySignal(data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-09-01")
        if not result.empty:
            for m in result["metadata"]:
                json.dumps(m)


class TestExpirationDaySignal:
    def test_attributes(self):
        s = ExpirationDaySignal()
        assert s.name == "expiration"
        assert s.signal_type == "calendar"
        assert any("\u4e00" <= c <= "\u9fff" for c in s.description)

    def test_detect_schema(self):
        s = ExpirationDaySignal()
        result = s.detect("000001.SZ", end_date="2026-07-17")
        for col in EXPECTED_COLS:
            assert col in result.columns
        assert result["direction"].isin(VALID_DIRECTIONS).all()

    def test_empty_on_short_data(self):
        s = ExpirationDaySignal()
        result = s.detect("000001.SZ", end_date="2026-07-01")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_metadata_jsonable(self):
        s = ExpirationDaySignal()
        result = s.detect("000001.SZ", end_date="2026-07-17")
        if not result.empty:
            for m in result["metadata"]:
                json.dumps(m)


class TestSeasonalPatternSignal:
    def test_attributes(self):
        s = SeasonalPatternSignal()
        assert s.name == "seasonal"
        assert s.signal_type == "calendar"
        assert any("\u4e00" <= c <= "\u9fff" for c in s.description)

    def test_detect_schema(self):
        mock_ds = MagicMock()
        df = _make_ohlcv(20, seed=1)
        mock_ds.get_index_daily.return_value = df
        s = SeasonalPatternSignal(years_lookback=3, data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        for col in EXPECTED_COLS:
            assert col in result.columns
        if not result.empty:
            assert result["direction"].isin(VALID_DIRECTIONS).all()

    def test_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_index_daily.return_value = pd.DataFrame()
        s = SeasonalPatternSignal(years_lookback=3, data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_metadata_jsonable(self):
        mock_ds = MagicMock()
        df = _make_ohlcv(20, seed=1)
        mock_ds.get_index_daily.return_value = df
        s = SeasonalPatternSignal(years_lookback=3, data_source=mock_ds)
        result = s.detect("000001.SZ", end_date="2026-07-15")
        if not result.empty:
            for m in result["metadata"]:
                json.dumps(m)
