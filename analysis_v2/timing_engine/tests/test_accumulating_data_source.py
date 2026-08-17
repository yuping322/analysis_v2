"""Tests for AccumulatingDataSource."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from analysis_v2.core.types import BarEvent
from analysis_v2.timing_engine.accumulating_data_source import AccumulatingDataSource


class MockBase:
    def __init__(self):
        self.minute_calls = []
        self.daily_calls = []

    def get_stock_minute(self, symbol, date, freq="5min"):
        self.minute_calls.append((symbol, date, freq))
        return pd.DataFrame(
            {"close": [10.0]},
            index=pd.DatetimeIndex([datetime(2026, 4, 27, 14, 0)]),
        )

    def get_stock_daily(
        self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"
    ):
        self.daily_calls.append((symbol, start_date, end_date, count, adjust))
        return pd.DataFrame(
            {"close": [10.0]},
            index=pd.DatetimeIndex([datetime(2026, 4, 27)]),
        )

    def get_index_daily(self, symbol, start_date=None, end_date=None, count=None):
        return pd.DataFrame(
            {"close": [5000.0]}, index=pd.DatetimeIndex([datetime(2026, 4, 27)])
        )

    def is_available(self):
        return True


@pytest.fixture
def ds():
    return AccumulatingDataSource(MockBase(), "000001", "2026-04-28")


def _make_bar(symbol="000001", freq="5min", ts=None, **kwargs):
    defaults = {
        "open": 11.41,
        "high": 11.45,
        "low": 11.40,
        "close": 11.43,
        "volume": 1000,
        "amount": 11430.0,
    }
    defaults.update(kwargs)
    return BarEvent(
        symbol=symbol,
        freq=freq,
        timestamp=ts or datetime(2026, 4, 28, 14, 20),
        **defaults,
    )


class TestConstructor:
    def test_initial_state(self, ds):
        assert ds.symbol == "000001"
        assert ds.replay_date == "2026-04-28"
        assert ds._minute_bars == {}
        assert ds._daily_bar is None


class TestAppendMinuteBar:
    def test_append_one_bar(self, ds):
        bar = _make_bar()
        ds.append_minute_bar(bar)
        result = ds.get_stock_minute("000001", "2026-04-28", "5min")
        assert len(result) == 1
        assert result["close"].iloc[0] == 11.43

    def test_append_two_bars_accumulates(self, ds):
        bar1 = _make_bar(ts=datetime(2026, 4, 28, 14, 20), close=11.43)
        bar2 = _make_bar(ts=datetime(2026, 4, 28, 14, 25), close=11.45)
        ds.append_minute_bar(bar1)
        ds.append_minute_bar(bar2)
        result = ds.get_stock_minute("000001", "2026-04-28", "5min")
        assert len(result) == 2
        assert result["close"].iloc[0] == 11.43
        assert result["close"].iloc[1] == 11.45


class TestGetStockMinute:
    def test_empty_initially(self, ds):
        result = ds.get_stock_minute("000001", "2026-04-28", "5min")
        assert result.empty

    def test_passes_through_non_replay_symbol(self, ds):
        result = ds.get_stock_minute("600036", "2026-04-28", "5min")
        assert len(result) == 1
        assert result["close"].iloc[0] == 10.0

    def test_passes_through_different_date(self, ds):
        result = ds.get_stock_minute("000001", "2026-04-27", "5min")
        assert len(result) == 1
        assert result["close"].iloc[0] == 10.0

    def test_multiple_append_same_freq(self, ds):
        for i in range(3):
            bar = _make_bar(
                ts=datetime(2026, 4, 28, 14, 20 + i * 5),
                close=11.40 + i * 0.02,
            )
            ds.append_minute_bar(bar)
        result = ds.get_stock_minute("000001", "2026-04-28", "5min")
        assert len(result) == 3

    def test_different_freqs_independent(self, ds):
        bar_5min = _make_bar(freq="5min")
        bar_1min = _make_bar(freq="1min", ts=datetime(2026, 4, 28, 14, 21))
        ds.append_minute_bar(bar_5min)
        ds.append_minute_bar(bar_1min)
        result_5 = ds.get_stock_minute("000001", "2026-04-28", "5min")
        result_1 = ds.get_stock_minute("000001", "2026-04-28", "1min")
        assert len(result_5) == 1
        assert len(result_1) == 1


class TestGetStockDaily:
    def test_daily_bar_appended(self, ds):
        daily = _make_bar(
            freq="day",
            open=11.40,
            high=11.46,
            low=11.38,
            close=11.44,
            volume=50000,
            amount=571000.0,
            ts=datetime(2026, 4, 28, 15, 0),
        )
        ds.set_daily_bar(daily)
        result = ds.get_stock_daily("000001")
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2
        assert result["close"].iloc[-1] == 11.44

    def test_daily_bar_empty_base(self, ds):
        class EmptyMock(MockBase):
            def get_stock_daily(self, symbol, **kw):
                return pd.DataFrame()

        ads = AccumulatingDataSource(EmptyMock(), "000001", "2026-04-28")
        daily = _make_bar(freq="day", ts=datetime(2026, 4, 28, 15, 0))
        ads.set_daily_bar(daily)
        result = ads.get_stock_daily("000001")
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 1


class TestDelegation:
    def test_is_available(self, ds):
        assert ds.is_available() is True

    def test_pass_through_method(self, ds):
        result = ds.get_index_daily("000300")
        assert result is not None

    def test_unknown_method_raises(self):
        ads = AccumulatingDataSource(None, "000001", "2026-04-28")
        with pytest.raises(AttributeError):
            ads.nonexistent_method()
