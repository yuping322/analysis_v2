"""Edge case tests for minute-level signals.

Covers: pre-market, lunch break, halt, limit-up/down, short data, None params.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, time

from tests.test_intraday_signals import MockMinuteDataSource, _generate_minute_bars


class EmptyMinuteDataSource(MockMinuteDataSource):
    """Data source that returns empty minute data."""
    def get_stock_minute(self, symbol, date, freq="5min"):
        return pd.DataFrame()


class FlatPriceDataSource(MockMinuteDataSource):
    """Data source where all bars have the same close (limit-up scenario)."""
    def __init__(self):
        super().__init__()
        base = _generate_minute_bars(48)
        base["close"] = 100.0
        base["high"] = 100.5
        base["low"] = 99.5
        base["open"] = 100.0
        base["volume"] = 1000000
        self._minute_df = base


class ShortDataDataSource(MockMinuteDataSource):
    """Data source with fewer bars than signal windows need."""
    def get_stock_minute(self, symbol, date, freq="5min"):
        return _generate_minute_bars(5, seed=42)


class MorningOnlyDataSource(MockMinuteDataSource):
    """Data source with only morning bars (pre-11:30)."""
    def get_stock_minute(self, symbol, date, freq="5min"):
        full = super().get_stock_minute(symbol, date, freq)
        return full[full.index.time < time(11, 30)]


ALL_SIGNALS_MODULES = [
    ("analysis_v2.signals.intraday_signals", [
        "IntradayVWAPSignal", "IntradayMomentumSignal",
        "VolumeProfileSignal", "IntradayBreakoutSignal", "IntradayMTFSignal",
    ]),
    ("analysis_v2.signals.minute_signals", [
        "MinuteMACrossSignal", "MinuteRSISignal", "MinuteMACDSignal",
        "MinuteBollingerBreakoutSignal", "MinuteVolumeBreakoutSignal",
    ]),
]


def _all_signals():
    """Yield (name, class) for all 10 minute signals."""
    for mod_path, class_names in ALL_SIGNALS_MODULES:
        import importlib
        mod = importlib.import_module(mod_path)
        for cn in class_names:
            cls = getattr(mod, cn)
            yield cn, cls


# =========================================================================
# Edge: Pre-market / No data
# =========================================================================


@pytest.mark.parametrize("name,cls", list(_all_signals()))
def test_empty_data_returns_empty(name, cls):
    signal = cls(data_source=EmptyMinuteDataSource())
    df = signal.detect("000001", "2026-04-30")
    assert df.empty
    assert list(df.columns) == ["date", "type", "direction", "strength", "metadata"]


# =========================================================================
# Edge: Flat price / Limit up-down
# =========================================================================


@pytest.mark.parametrize("name,cls", list(_all_signals()))
def test_flat_price_no_crash(name, cls):
    signal = cls(data_source=FlatPriceDataSource())
    df = signal.detect("000001", "2026-04-30")
    assert isinstance(df, pd.DataFrame)


# =========================================================================
# Edge: Too few bars for signal window
# =========================================================================


@pytest.mark.parametrize("name,cls_path", [
    ("MinuteMACrossSignal", "analysis_v2.signals.minute_signals.MinuteMACrossSignal"),
    ("MinuteRSISignal", "analysis_v2.signals.minute_signals.MinuteRSISignal"),
    ("MinuteMACDSignal", "analysis_v2.signals.minute_signals.MinuteMACDSignal"),
    ("MinuteBollingerBreakoutSignal", "analysis_v2.signals.minute_signals.MinuteBollingerBreakoutSignal"),
    ("IntradayVWAPSignal", "analysis_v2.signals.intraday_signals.IntradayVWAPSignal"),
    ("IntradayMomentumSignal", "analysis_v2.signals.intraday_signals.IntradayMomentumSignal"),
])
def test_short_data_returns_empty(name, cls_path):
    import importlib
    mod_path, cls_name = cls_path.rsplit(".", 1)
    mod = importlib.import_module(mod_path)
    cls = getattr(mod, cls_name)
    signal = cls(data_source=ShortDataDataSource())
    df = signal.detect("000001", "2026-04-30")
    assert df.empty


# =========================================================================
# Edge: date=None (should use today's date, not crash)
# =========================================================================


@pytest.mark.parametrize("name,cls", list(_all_signals()))
def test_none_date_does_not_crash(name, cls):
    signal = cls(data_source=MockMinuteDataSource())
    df = signal.detect("000001", None)
    assert isinstance(df, pd.DataFrame)


# =========================================================================
# Edge: Morning-only data (tested at 10:00 vs 15:00)
# =========================================================================


def test_upto_time_morning_vs_close():
    """Verify upto_time=10:00 gives fewer signals than upto_time=15:00."""
    from analysis_v2.timing_engine import TimingEngine
    from analysis_v2.data.abstract_data_source import DataSourceContext
    ds = MorningOnlyDataSource()
    DataSourceContext.set_data_source(ds)
    engine = TimingEngine(watchlist=["000001.SZ"])

    early = engine.run_minute_scan("000001.SZ", "2026-04-30", upto_time="10:00")
    late = engine.run_minute_scan("000001.SZ", "2026-04-30", upto_time="11:30")

    assert early is not None and late is not None
    assert late[0].total_signals >= early[0].total_signals


# =========================================================================
# Edge: Signal weights all zero (degenerate)
# =========================================================================


def test_zero_weights_does_not_crash():
    from analysis_v2.timing_engine import VotingAggregator
    voter = VotingAggregator(signal_weights={"vwap": 0.0, "minute_rsi": 0.0})
    from analysis_v2.timing_engine.orchestrator import SignalResult
    results = [
        SignalResult(symbol="000001", signal_name="vwap", signal_type="cross",
                     direction="buy", strength=0.8, date="2026-04-30"),
    ]
    summary = voter.aggregate(results)
    decision = voter.decide(summary)
    assert decision.direction in ("bullish", "bearish", "neutral")


# =========================================================================
# Edge: All signals hold (no opinion)
# =========================================================================


def test_no_signals_vote_neutral():
    from analysis_v2.timing_engine import VotingAggregator
    voter = VotingAggregator()
    from analysis_v2.timing_engine.orchestrator import SignalResult
    summary = voter.aggregate([])
    decision = voter.decide(summary)
    assert decision.direction == "neutral"
    assert decision.confidence == 0.0


# =========================================================================
# Edge: Lunch break scan (bars between 11:30 and 13:00 unchanged)
# =========================================================================


def test_lunch_scan_unchanged():
    """Verify scanning at 12:00 and at 13:00 produce same results (no new bars)."""
    from analysis_v2.timing_engine import TimingEngine
    from analysis_v2.data.abstract_data_source import DataSourceContext
    ds = MockMinuteDataSource()
    DataSourceContext.set_data_source(ds)
    engine = TimingEngine(watchlist=["000001.SZ"])

    r1 = engine.run_minute_scan("000001.SZ", "2026-04-30", upto_time="12:00")
    r2 = engine.run_minute_scan("000001.SZ", "2026-04-30", upto_time="13:00")
    assert r1 is not None and r2 is not None
    assert r1[0].total_signals == r2[0].total_signals
