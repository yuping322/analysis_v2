"""Shared utilities for tick fetching and BarEvent-to-DataFrame conversion.

Extracted from replay_verifier.py and runner.py to eliminate code duplication.
"""

from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from ..core.types import BarEvent, TickEvent

logger = logging.getLogger(__name__)


def fetch_ticks(
    client, symbol: str, date: str, max_ticks: int = 800
) -> pd.DataFrame | None:
    """Fetch tick data from mootdx client with pagination.

    Args:
        client: Mootdx client instance.
        symbol: Stock code with exchange suffix (e.g. "000001.SZ").
        date: Trading date string "YYYYMMDD".
        max_ticks: Maximum number of ticks to fetch.

    Returns:
        DataFrame with tick data, or None if no data available.
    """
    code = symbol.split(".", maxsplit=1)[0]
    page_size = 2000
    all_frames: list[pd.DataFrame] = []
    start = 0
    total = 0

    while True:
        remaining = max_ticks - total
        offset = min(page_size, remaining)
        if offset <= 0:
            break
        try:
            result = client.transactions(
                symbol=code,
                start=start,
                offset=offset,
                date=date,
            )
        except Exception as e:
            logger.error("Fetch ticks error at start=%d: %s", start, e)
            break
        if result is None:
            break
        df = pd.DataFrame(result) if isinstance(result, (dict, list)) else result
        if df.empty:
            break
        all_frames.append(df)
        total += len(df)
        start += len(df)
        if len(df) < offset:
            break

    if not all_frames:
        return None

    full = pd.concat(all_frames, ignore_index=True)
    full = full.iloc[::-1].reset_index(drop=True)
    logger.info("Fetched %d ticks for %s on %s", len(full), code, date)
    return full


def row_to_tick(row, symbol: str, date: str | None = None) -> TickEvent:
    """Convert a mootdx DataFrame row to a TickEvent.

    Args:
        row: DataFrame row or Series with 'time', 'price', 'vol'/'volume',
             'amount', 'buyorsell'/'direction' columns.
        symbol: Stock code with exchange suffix (e.g. "000001.SZ").
        date: Trading date in YYYYMMDD format. If None, uses today's date.

    Returns:
        TickEvent populated from the row data.
    """
    code = symbol.split(".", maxsplit=1)[0]
    time_val = str(row.get("time", "0")).strip()
    if ":" in time_val:
        parts = time_val.split(":")
        h, m, s = int(parts[0]), int(parts[1]), int(parts[2]) if len(parts) > 2 else 0
    else:
        t = int(float(time_val))
        h, m, s = t // 10000, (t // 100) % 100, t % 100
    if date:
        ts = datetime.strptime(date, "%Y%m%d").replace(
            hour=h, minute=m, second=s, microsecond=0
        )
    else:
        ts = datetime.now().replace(hour=h, minute=m, second=s, microsecond=0)
    price = float(row.get("price", 0))
    volume = int(float(row.get("vol", row.get("volume", 0))))
    amount = float(row.get("amount", 0)) or price * volume
    dir_raw = int(row.get("buyorsell", row.get("direction", 0)))
    direction = {0: "neutral", 1: "buy", 2: "sell"}.get(dir_raw, "neutral")
    return TickEvent(
        symbol=symbol,
        price=price,
        volume=volume,
        amount=amount,
        timestamp=ts,
        direction=direction,
    )


def bar_to_dataframe(bar: BarEvent) -> pd.DataFrame:
    """Convert a BarEvent to a 1-row DataFrame.

    Args:
        bar: Completed bar event.

    Returns:
        Single-row DataFrame with open/high/low/close/volume/amount columns
        indexed by the bar timestamp.
    """
    return pd.DataFrame(
        [
            {
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
                "volume": bar.volume,
                "amount": bar.amount,
            }
        ],
        index=pd.DatetimeIndex([bar.timestamp]),
    )


def _find_bar_index(bars: list[dict], target_time) -> int | None:
    """Binary search to find the first bar index where bar['time'] >= target_time.

    Replaces O(n) linear scans with O(log n) bisect for signal event matching.

    Args:
        bars: Sorted list of bar dicts with 'time' keys.
        target_time: The timestamp to search for.

    Returns:
        Index of the first bar meeting the condition, or None.
    """
    import bisect

    times = [b["time"] for b in bars]
    idx = bisect.bisect_left(times, target_time)
    if idx < len(bars):
        return idx
    return None
