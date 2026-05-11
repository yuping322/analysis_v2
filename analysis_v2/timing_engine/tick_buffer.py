"""Tick data ring buffer for realtime pipeline.

Maintains per-symbol circular buffers of tick events.
Thread-safe for concurrent producer (polling thread) and consumer (bar builder).
"""

from __future__ import annotations

import threading
from collections import deque
from datetime import datetime

import pandas as pd

from ..core.types import TickEvent


class TickBuffer:
    """Per-symbol tick ring buffer.

    Thread-safe: uses per-symbol locks for writes, global lock for symbol management.

    Attributes:
        max_ticks: Max tick events per symbol (older ones evicted).
    """

    def __init__(self, max_ticks: int = 20000):
        self._max_ticks = max_ticks
        self._buffers: dict[str, deque] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._global_lock = threading.Lock()

    def _get_lock(self, symbol: str) -> threading.Lock:
        with self._global_lock:
            if symbol not in self._locks:
                self._locks[symbol] = threading.Lock()
            return self._locks[symbol]

    def _get_buffer(self, symbol: str) -> deque:
        with self._global_lock:
            if symbol not in self._buffers:
                self._buffers[symbol] = deque(maxlen=self._max_ticks)
            return self._buffers[symbol]

    def append(self, symbol: str, ticks_df: pd.DataFrame) -> int:
        """Append tick data from mootdx transaction() DataFrame.

        Parses the DataFrame into TickEvent objects and appends them to the buffer.
        Only appends ticks with timestamps newer than the last known tick.

        Args:
            symbol: Stock code.
            ticks_df: DataFrame from mootdx client.transaction().

        Returns:
            Number of NEW ticks appended.
        """
        if ticks_df is None or ticks_df.empty:
            return 0

        events = self._df_to_events(symbol, ticks_df)
        if not events:
            return 0

        lock = self._get_lock(symbol)
        buf = self._get_buffer(symbol)

        with lock:
            # Find last timestamp in buffer to avoid duplicates
            last_ts = buf[-1].timestamp if buf else datetime.min

            count = 0
            for ev in events:
                if ev.timestamp > last_ts:
                    buf.append(ev)
                    count += 1
                    last_ts = ev.timestamp

        return count

    def _df_to_events(self, symbol: str, df: pd.DataFrame) -> list[TickEvent]:
        """Convert mootdx transaction DataFrame to TickEvent list."""
        events: list[TickEvent] = []

        # Mootdx transaction data columns vary by version.
        # Typical columns: time (int HHMMSS), price, vol, amount, buyorsell
        # Or with datetime index if to_data() processed it.
        has_time = "time" in df.columns
        has_price = "price" in df.columns
        has_vol = "vol" in df.columns or "volume" in df.columns
        has_amount = "amount" in df.columns
        has_dir = "buyorsell" in df.columns or "direction" in df.columns
        has_datetime_index = isinstance(df.index, pd.DatetimeIndex)

        if not has_price or not (has_time or has_datetime_index):
            return events

        vol_col = (
            "volume"
            if "volume" in df.columns
            else ("vol" if "vol" in df.columns else None)
        )
        dir_col = (
            "direction"
            if "direction" in df.columns
            else ("buyorsell" if "buyorsell" in df.columns else None)
        )

        for _, row in df.iterrows():
            try:
                if has_datetime_index:
                    ts = row.name.to_pydatetime()
                elif has_time:
                    t = int(row["time"])
                    h, m, s = t // 10000, (t // 100) % 100, t % 100
                    ts = datetime.now().replace(
                        hour=h, minute=m, second=s, microsecond=0
                    )
                else:
                    continue

                price = float(row["price"])
                volume = int(float(row[vol_col])) if vol_col and vol_col in row else 0
                amount = (
                    float(row["amount"])
                    if has_amount and "amount" in row
                    else price * volume
                )

                direction = "neutral"
                if dir_col and dir_col in row:
                    d = int(row[dir_col])
                    if d == 1:
                        direction = "buy"
                    elif d == 2:
                        direction = "sell"

                events.append(
                    TickEvent(
                        symbol=symbol,
                        price=price,
                        volume=volume,
                        amount=amount,
                        timestamp=ts,
                        direction=direction,
                    )
                )
            except (ValueError, TypeError, KeyError):
                continue

        return events

    def get_ticks(
        self,
        symbol: str,
        since: datetime | None = None,
    ) -> list[TickEvent]:
        """Get tick events for a symbol, optionally filtered by time.

        Args:
            symbol: Stock code.
            since: If provided, only return ticks after this timestamp.

        Returns:
            List of TickEvent objects (newest last).
        """
        buf = self._get_buffer(symbol)
        lock = self._get_lock(symbol)

        with lock:
            if not buf:
                return []

            if since is None:
                return list(buf)

            return [ev for ev in buf if ev.timestamp > since]

    def get_last_tick(self, symbol: str) -> TickEvent | None:
        """Get the most recent tick for a symbol.

        Args:
            symbol: Stock code.

        Returns:
            TickEvent or None if no data.
        """
        buf = self._get_buffer(symbol)
        lock = self._get_lock(symbol)

        with lock:
            return buf[-1] if buf else None

    def get_last_timestamp(self, symbol: str) -> datetime | None:
        """Get timestamp of the most recent tick.

        Useful for the poller to know where to resume.
        """
        last = self.get_last_tick(symbol)
        return last.timestamp if last else None

    def get_ohlcv(
        self,
        symbol: str,
        since: datetime | None = None,
    ) -> pd.DataFrame:
        """Aggregate ticks into OHLCV DataFrame.

        This provides raw tick data grouped into OHLCV format.
        For proper bar building with configurable frequencies, use BarBuilder.

        Args:
            symbol: Stock code.
            since: Only include ticks after this time.

        Returns:
            DataFrame with columns: open, high, low, close, volume, amount.
            Index is DatetimeIndex of individual tick timestamps (unsorted).
        """
        ticks = self.get_ticks(symbol, since)
        if not ticks:
            return pd.DataFrame()

        records = []
        for t in ticks:
            records.append(
                {
                    "open": t.price,
                    "high": t.price,
                    "low": t.price,
                    "close": t.price,
                    "volume": t.volume,
                    "amount": t.amount,
                }
            )

        df = pd.DataFrame(records, index=[t.timestamp for t in ticks])
        return df

    def clear(self, symbol: str | None = None) -> None:
        """Clear buffer for a symbol or all symbols.

        Args:
            symbol: Stock code. None clears all.
        """
        with self._global_lock:
            if symbol is None:
                self._buffers.clear()
                self._locks.clear()
            else:
                self._buffers.pop(symbol, None)
                self._locks.pop(symbol, None)

    @property
    def symbols(self) -> list[str]:
        """List of symbols with buffered data."""
        with self._global_lock:
            return list(self._buffers.keys())

    @property
    def tick_counts(self) -> dict[str, int]:
        """Number of buffered ticks per symbol."""
        result = {}
        with self._global_lock:
            for sym, buf in self._buffers.items():
                result[sym] = len(buf)
        return result
