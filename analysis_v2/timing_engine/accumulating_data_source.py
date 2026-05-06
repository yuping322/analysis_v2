"""Accumulating data source — wraps AbstractDataSource and accumulates replay bars.

Provides an incremental data view during tick replay: as each 5min bar completes,
it is appended to an internal buffer. Calls to get_stock_minute() for the replay
symbol+date return only the accumulated replay bars (not the DB data for that date),
while all other calls are delegated transparently to the base data source.

This allows minute signals to see a progressively growing dataset during replay,
simulating real-time conditions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from ..core.types import BarEvent
from ..data.abstract_data_source import (
    AbstractDataSource,
    AdjustType,
    MinuteFreq,
)

_MISSING = object()


class AccumulatingDataSource:
    """Wraps an AbstractDataSource and accumulates replay bars.

    Usage:
        base = DataSourceContext.get_data_source()
        ads = AccumulatingDataSource(base, symbol="000001", replay_date="2026-04-28")

        # During replay, on each bar completion:
        ads.append_minute_bar(bar_5min)

        # At market close:
        ads.set_daily_bar(daily_bar)

        # Signal detection sees only accumulated bars for replay date:
        DataSourceContext.set_data_source(ads)

    Attributes:
        symbol: Stock code being replayed.
        replay_date: Trading date string "YYYY-MM-DD" being replayed.
    """

    def __init__(
        self,
        base_ds: AbstractDataSource | None,
        symbol: str,
        replay_date: str,
    ):
        self._base = base_ds
        self.symbol = symbol
        self.replay_date = replay_date

        self._minute_bars: Dict[str, pd.DataFrame] = {}
        self._daily_bar: Optional[pd.DataFrame] = None

    def append_minute_bar(self, bar: BarEvent) -> None:
        df = self._bar_to_dataframe(bar)
        freq = bar.freq
        if freq in self._minute_bars:
            self._minute_bars[freq] = pd.concat(
                [self._minute_bars[freq], df]
            )
        else:
            self._minute_bars[freq] = df

    def set_daily_bar(self, bar: BarEvent) -> None:
        self._daily_bar = self._bar_to_dataframe(bar)

    def get_stock_minute(
        self,
        symbol: str,
        date: str,
        freq: MinuteFreq = "5min",
    ) -> pd.DataFrame:
        """Return accumulated replay bars for the replay symbol+date.

        For other symbols or dates, delegates transparently to the base DS.
        """
        if symbol == self.symbol and date == self.replay_date:
            return self._minute_bars.get(freq, pd.DataFrame()).copy()
        if self._base is not None:
            return self._base.get_stock_minute(symbol, date, freq)
        return pd.DataFrame()

    def get_stock_daily(
        self,
        symbol: str | List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: AdjustType = "qfq",
    ) -> pd.DataFrame | Dict[str, pd.DataFrame]:
        """Return base daily data with replay daily bar appended when applicable."""
        if self._base is not None:
            result = self._base.get_stock_daily(
                symbol, start_date=start_date, end_date=end_date,
                count=count, adjust=adjust,
            )
            if isinstance(result, dict):
                return result
        else:
            result = pd.DataFrame()

        if symbol == self.symbol and self._daily_bar is not None:
            if result.empty:
                return self._daily_bar.copy()
            if self._daily_bar.index[-1] > result.index[-1]:
                result = pd.concat([result, self._daily_bar])

        return result

    def is_available(self) -> bool:
        if self._base is not None:
            return self._base.is_available()
        return False

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name in (
            "symbol", "replay_date",
            "append_minute_bar", "set_daily_bar",
            "get_stock_minute", "get_stock_daily", "is_available",
        ):
            raise AttributeError(name)
        if self._base is not None:
            return getattr(self._base, name)
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'"
        )

    @staticmethod
    def _bar_to_dataframe(bar: BarEvent) -> pd.DataFrame:
        return pd.DataFrame(
            [{
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
                "volume": bar.volume,
                "amount": bar.amount,
            }],
            index=pd.DatetimeIndex([bar.timestamp]),
        )
