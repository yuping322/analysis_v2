"""Tests for BarBuilder — tick → OHLCV bar synthesis."""
from __future__ import annotations


import pytest
from datetime import datetime, time

from analysis_v2.timing_engine.bar_builder import BarBuilder, _round_to_bar
from analysis_v2.timing_engine._tick_utils import bar_to_dataframe
from analysis_v2.core.types import TickEvent, BarEvent


def _tick(symbol="000001", price=10.0, volume=1000, amount=10000.0,
          hour=9, minute=31, second=0, direction="neutral"):
    ts = datetime(2026, 5, 5, hour, minute, second)
    return TickEvent(symbol=symbol, price=price, volume=volume,
                     amount=amount, timestamp=ts, direction=direction)


# ── 单笔 tick 初始化 bar 状态 ─────────────────────────

class TestSingleTick:
    def test_sets_open_high_low_close_to_price(self):
        bb = BarBuilder(freqs=["5min"])
        bb.on_tick(_tick(price=10.5, volume=200, amount=2100))
        state = bb._bars["000001"]["5min"]
        assert state["open"] == 10.5
        assert state["high"] == 10.5
        assert state["low"] == 10.5
        assert state["close"] == 10.5
        assert state["volume"] == 200
        assert state["amount"] == 2100

    def test_bar_key_is_set(self):
        bb = BarBuilder(freqs=["5min"])
        bb.on_tick(_tick(hour=9, minute=35))
        state = bb._bars["000001"]["5min"]
        assert state["bar_key"] is not None
        assert state["start_time"] is not None


# ── 多笔 tick 累积 OHLCV ──────────────────────────────

class TestMultipleTicks:
    def test_high_increases_low_decreases(self):
        bb = BarBuilder(freqs=["5min"])
        bb.on_tick(_tick(price=10.0))
        bb.on_tick(_tick(price=10.5))
        bb.on_tick(_tick(price=9.5))
        state = bb._bars["000001"]["5min"]
        assert state["open"] == 10.0
        assert state["high"] == 10.5
        assert state["low"] == 9.5
        assert state["close"] == 9.5

    def test_volume_and_amount_accumulate(self):
        bb = BarBuilder(freqs=["5min"])
        bb.on_tick(_tick(price=10.0, volume=100, amount=1000))
        bb.on_tick(_tick(price=10.5, volume=200, amount=2100))
        state = bb._bars["000001"]["5min"]
        assert state["volume"] == 300
        assert state["amount"] == 3100

    def test_close_is_last_price(self):
        bb = BarBuilder(freqs=["5min"])
        for p in [10.0, 10.2, 10.1, 10.3]:
            bb.on_tick(_tick(price=p))
        assert bb._bars["000001"]["5min"]["close"] == 10.3

    def test_multiple_symbols_independent(self):
        bb = BarBuilder(freqs=["5min"])
        bb.on_tick(_tick(symbol="A", price=10.0))
        bb.on_tick(_tick(symbol="B", price=20.0))
        assert bb._bars["A"]["5min"]["open"] == 10.0
        assert bb._bars["B"]["5min"]["open"] == 20.0


# ── Bar 完成回调 ───────────────────────────────────────

class TestBarCompletion:
    def test_cross_5min_boundary_fires_callback(self):
        received = []

        def on_bar(bar):
            received.append(bar)

        bb = BarBuilder(freqs=["5min"])
        bb.on_bar_completed = on_bar
        # 09:30 is start of first 5min bar (09:30-09:34)
        bb.on_tick(_tick(hour=9, minute=31, price=10.0))
        # 09:35 starts a new 5min bar → the 09:30-09:34 bar completes
        bb.on_tick(_tick(hour=9, minute=35, price=10.5))
        assert len(received) == 1
        assert received[0].freq == "5min"
        assert received[0].open == 10.0
        assert received[0].close == 10.0
        assert received[0].timestamp.hour == 9
        assert received[0].timestamp.minute == 30

    def test_callback_bar_event_shape(self):
        received = []

        def on_bar(bar):
            received.append(bar)

        bb = BarBuilder(freqs=["5min"])
        bb.on_bar_completed = on_bar
        bb.on_tick(_tick(hour=9, minute=31, price=10.0, volume=100, amount=1000))
        # 09:32 tick makes high=10.5 → still same bar (09:30-09:34)
        bb.on_tick(_tick(hour=9, minute=32, price=10.5, volume=50, amount=525))
        # 09:35 is a new bar → 09:30-09:34 bar completes with first 2 ticks only
        bb.on_tick(_tick(hour=9, minute=35, price=9.5))
        assert len(received) == 1
        ev = received[0]
        assert ev.symbol == "000001"
        assert ev.open == 10.0
        assert ev.high == 10.5
        assert ev.low == 10.0      # the 9.5 tick belongs to the NEXT bar
        assert ev.close == 10.5
        assert ev.volume == 150
        assert ev.amount == 1525
        assert ev.completed is True


# ── Flush ──────────────────────────────────────────────

class TestFlush:
    def test_flush_emits_incomplete_bar(self):
        received = []

        def on_bar(bar):
            received.append(bar)

        bb = BarBuilder(freqs=["5min"])
        bb.on_bar_completed = on_bar
        bb.on_tick(_tick(hour=13, minute=0, price=10.0))
        bb.flush("000001")
        assert len(received) == 1

    def test_flush_clears_bar_state(self):
        bb = BarBuilder(freqs=["5min"])
        bb.on_tick(_tick(hour=9, minute=31))
        bb.flush("000001")
        state = bb._bars["000001"]["5min"]
        assert state["bar_key"] is None
        assert state["volume"] == 0


# ── 午休跳空 ───────────────────────────────────────────

class TestLunchBreak:
    def test_tick_during_lunch_rounded_to_afternoon(self):
        bb = BarBuilder(freqs=["5min"])
        # 11:28 → 5min bar at 11:25
        bb.on_tick(_tick(hour=11, minute=28, price=10.0))
        # 11:32 → lunch → resets to 13:00
        bb.on_tick(_tick(hour=11, minute=32, price=10.5))
        state = bb._bars["000001"]["5min"]
        # 13:00 is a new bar_key in minutes
        assert state["open"] == 10.5

    def test_afternoon_bar_independent_from_morning(self):
        bb = BarBuilder(freqs=["5min"])
        bb.on_tick(_tick(hour=9, minute=31, price=10.0))
        morning_state = bb._bars["000001"]["5min"]["high"]
        bb.on_tick(_tick(hour=13, minute=1, price=20.0))
        state = bb._bars["000001"]["5min"]
        assert state["open"] == 20.0  # new bar, not continued from morning


# ── 多频率 ─────────────────────────────────────────────

class TestMultipleFrequencies:
    def test_1min_and_5min_independent(self):
        bb = BarBuilder(freqs=["1min", "5min"])
        bb.on_tick(_tick(hour=9, minute=31, price=10.0))
        assert "1min" in bb._bars["000001"]
        assert "5min" in bb._bars["000001"]
        assert bb._bars["000001"]["1min"]["open"] == 10.0
        assert bb._bars["000001"]["5min"]["open"] == 10.0

    def test_1min_completes_every_minute(self):
        received = []

        def on_bar(bar):
            received.append(bar)

        bb = BarBuilder(freqs=["1min"])
        bb.on_bar_completed = on_bar
        bb.on_tick(_tick(hour=9, minute=31, price=10.0))
        # 09:32 starts a new 1min bar
        bb.on_tick(_tick(hour=9, minute=32, price=10.5))
        assert len(received) == 1
        assert received[0].freq == "1min"


# ── _round_to_bar ─────────────────────────────────────

class TestRoundToBar:
    def test_normal_morning_bar(self):
        # 09:35 → first 5min boundary after 09:30
        assert _round_to_bar(9 * 60 + 35, 5) == 9 * 60 + 35

    def test_lunch_resets_to_afternoon(self):
        # 11:30 → lunch → 13:00
        assert _round_to_bar(11 * 60 + 30, 5) == 13 * 60
        # 12:00 → lunch → 13:00
        assert _round_to_bar(12 * 60 + 0, 5) == 13 * 60

    def test_before_market_open(self):
        # 09:15 → rounds to 09:30
        assert _round_to_bar(9 * 60 + 15, 5) == 9 * 60 + 30

    def test_after_market_close(self):
        # 15:05 → rounds to 15:00
        assert _round_to_bar(15 * 60 + 5, 5) == 15 * 60
