"""Bar builder — aggregates tick events into OHLCV bars.

Maintains per-symbol, per-frequency bar state.
Emits BarEvent when a bar completes.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime

import pandas as pd
import pytz

from ..core.types import BarEvent, TickEvent
from .config import (
    MARKET_AFTERNOON_OPEN,
    MARKET_CLOSE,
    MARKET_MORNING_CLOSE,
    MARKET_OPEN,
)

logger = logging.getLogger(__name__)

FREQ_DURATIONS: dict[str, int] = {
    "1min": 1,
    "5min": 5,
}

_SHANGHAI_TZ = pytz.timezone("Asia/Shanghai")


def _round_to_bar(minute_of_day: int, freq_minutes: int) -> int:
    """Round minute-of-day down to nearest bar boundary.

    Accounts for the lunch break (11:30-13:00) by treating
    morning and afternoon as separate sessions.
    """
    if minute_of_day < MARKET_OPEN:
        return MARKET_OPEN
    if MARKET_MORNING_CLOSE < minute_of_day < MARKET_AFTERNOON_OPEN:
        return MARKET_AFTERNOON_OPEN
    if minute_of_day >= MARKET_CLOSE:
        return MARKET_CLOSE

    session_start = (
        MARKET_OPEN if minute_of_day < MARKET_MORNING_CLOSE else MARKET_AFTERNOON_OPEN
    )
    offset = minute_of_day - session_start
    bar_offset = (offset // freq_minutes) * freq_minutes
    return session_start + bar_offset


def _minute_of_day(dt: datetime) -> int:
    if dt.tzinfo is not None:
        dt = dt.astimezone(_SHANGHAI_TZ)
    return dt.hour * 60 + dt.minute


def _to_shanghai(dt: datetime) -> datetime:
    if dt.tzinfo is not None:
        return dt.astimezone(_SHANGHAI_TZ)
    return _SHANGHAI_TZ.localize(dt)


class BarBuilder:
    """Aggregates tick events into OHLCV bars.

    Usage:
        builder = BarBuilder(freqs=["1min", "5min"])
        builder.on_bar_completed = my_callback

        for tick in tick_stream:
            builder.on_tick(tick)
            # callback fires when a bar completes

    Attributes:
        freqs: List of bar frequencies to build.
        on_bar_completed: Callback receiving BarEvent.
    """

    def __init__(self, freqs: list[str] | None = None):
        self.freqs = freqs or ["1min", "5min"]
        self.on_bar_completed: Callable[[BarEvent], None] | None = None

        self._bars: dict[str, dict[str, dict]] = defaultdict(
            lambda: {f: self._empty_bar() for f in self.freqs}
        )

    def on_tick(self, tick: TickEvent) -> None:
        """Process a single tick event, updating all frequency bars.

        Args:
            tick: Incoming tick event.
        """
        for freq in self.freqs:
            self._update_bar(tick, freq)

    def on_ticks_batch(self, symbol: str, ticks_df: pd.DataFrame) -> None:
        """Process a batch of tick events from a DataFrame.

        Args:
            symbol: Stock code.
            ticks_df: DataFrame with columns matching TickEvent fields.
                Expected: price, volume, amount, timestamp (or time).
        """
        for _, row in ticks_df.iterrows():
            try:
                price = float(row.get("price", 0))
                volume = int(float(row.get("vol", row.get("volume", 0))))
                amount = float(row.get("amount", 0))

                if "timestamp" in row and pd.notna(row["timestamp"]):
                    ts = pd.to_datetime(row["timestamp"]).to_pydatetime()
                elif isinstance(ticks_df.index, pd.DatetimeIndex):
                    ts = row.name.to_pydatetime()
                else:
                    continue

                tick = TickEvent(
                    symbol=symbol,
                    price=price,
                    volume=volume,
                    amount=amount,
                    timestamp=ts,
                )
                self.on_tick(tick)
            except (ValueError, TypeError, KeyError):
                continue

    def _update_bar(self, tick: TickEvent, freq: str) -> None:
        """Update the bar for one symbol+frequency with a tick."""
        freq_min = FREQ_DURATIONS.get(freq)
        if freq_min is None:
            return

        mod = _minute_of_day(tick.timestamp)
        bar_start = _round_to_bar(mod, freq_min)
        bar_key = bar_start
        sym = tick.symbol

        if freq not in self._bars[sym]:
            self._bars[sym][freq] = self._empty_bar()

        current = self._bars[sym][freq]

        if current["bar_key"] is not None and bar_key != current["bar_key"]:
            # Bar completed — emit and start new
            self._emit_bar(sym, freq, current)
            self._bars[sym][freq] = self._empty_bar()
            current = self._bars[sym][freq]

        if current["bar_key"] is None:
            current["bar_key"] = bar_key
            current["open"] = tick.price
            current["high"] = tick.price
            current["low"] = tick.price
            sh_tick = _to_shanghai(tick.timestamp)
            current["start_time"] = _SHANGHAI_TZ.localize(
                datetime(
                    sh_tick.year,
                    sh_tick.month,
                    sh_tick.day,
                    bar_key // 60,
                    bar_key % 60,
                    0,
                    0,
                )
            )
        else:
            current["high"] = max(current["high"], tick.price)
            current["low"] = min(current["low"], tick.price)

        current["close"] = tick.price
        current["volume"] += tick.volume
        current["amount"] += tick.amount

    def _emit_bar(self, symbol: str, freq: str, bar: dict) -> None:
        """Emit a completed bar event."""
        if bar["bar_key"] is None:
            return

        event = BarEvent(
            symbol=symbol,
            freq=freq,
            open=bar["open"],
            high=bar["high"],
            low=bar["low"],
            close=bar["close"],
            volume=bar["volume"],
            amount=bar["amount"],
            timestamp=bar["start_time"],
            completed=True,
        )

        if self.on_bar_completed:
            try:
                self.on_bar_completed(event)
            except Exception as e:
                logger.error("Bar callback error for %s %s: %s", symbol, freq, e)

    def flush(self, symbol: str | None = None) -> None:
        """Force-emit all incomplete bars (e.g., at market close).

        Args:
            symbol: If provided, flush only this symbol. None flushes all.
        """
        symbols = [symbol] if symbol else list(self._bars.keys())

        for sym in symbols:
            if sym not in self._bars:
                continue
            for freq in self.freqs:
                bar = self._bars[sym].get(freq)
                if bar and bar["bar_key"] is not None:
                    self._emit_bar(sym, freq, bar)
                    self._bars[sym][freq] = self._empty_bar()

    def clear(self, symbol: str | None = None) -> None:
        """Reset bar state for a symbol or all symbols."""
        if symbol is None:
            self._bars.clear()
        else:
            self._bars.pop(symbol, None)

    @staticmethod
    def _empty_bar() -> dict:
        return {
            "bar_key": None,
            "open": 0.0,
            "high": 0.0,
            "low": float("inf"),
            "close": 0.0,
            "volume": 0,
            "amount": 0.0,
            "start_time": None,
        }
