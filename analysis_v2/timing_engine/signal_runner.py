"""Realtime signal runner — bridges bar events to SignalBase.detect().

Maintains per-symbol OHLCV history and provides a HybridDataSource
wrapper that merges historical data with realtime bars.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from ..core.types import BarEvent
from ..core.data_context import DataSourceContext
from ..core.types import DataSourceLike as AbstractDataSource
from ._tick_utils import bar_to_dataframe

logger = logging.getLogger(__name__)


class HybridDataSource:
    """Wraps an AbstractDataSource and injects realtime bar data.

    When get_stock_daily is called, it merges the base data source's
    historical data with the latest realtime bar from the SignalRunner.
    This allows existing SignalBase.detect() to see the new bar without
    any code changes.

    Usage:
        base = DataSourceContext.get_data_source()
        runner = RealtimeSignalRunner(base)
        hybrid = HybridDataSource(base, runner)
        DataSourceContext.set_data_source(hybrid)
    """

    def __init__(self, base: AbstractDataSource, runner: RealtimeSignalRunner):
        self._base = base
        self._runner = runner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def is_available(self) -> bool:
        return self._base.is_available()

    def get_stock_daily(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """Get daily data with realtime bar appended."""
        result = self._base.get_stock_daily(symbol, start_date, end_date, count, adjust)
        if isinstance(result, dict):
            result = result.get(symbol, pd.DataFrame())
        if not isinstance(result, pd.DataFrame) or result.empty:
            return pd.DataFrame()

        extra = self._runner.get_latest_bar(symbol)
        if extra is not None and not extra.empty:
            if extra.index[-1] > result.index[-1]:
                result = pd.concat([result, extra])
        return pd.DataFrame(result)

    def get_stock_minute(
        self,
        symbol: str,
        date: str,
        freq: str = "5min",
    ) -> pd.DataFrame:
        """Get minute data with realtime bar appended."""
        df = self._base.get_stock_minute(symbol, date, freq)
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            return pd.DataFrame()

        extra = self._runner.get_latest_bar(symbol, freq=freq)
        if extra is not None and not extra.empty:
            if extra.index[-1] > df.index[-1]:
                df = pd.concat([df, extra])
        return pd.DataFrame(df)


class RealtimeSignalRunner:
    """Manages per-symbol bar history for HybridDataSource consumption.

    Maintains a bounded in-memory buffer of completed bars. Used by
    HybridDataSource to inject the latest realtime bar into existing
    signal detection pipelines transparently.

    Usage:
        runner = RealtimeSignalRunner()
        builder.on_bar_completed = runner.on_bar
    """

    def __init__(
        self,
        data_source: AbstractDataSource | None = None,
        max_history: int = 500,
    ):
        self._data_source = data_source
        self._history: dict[str, list[pd.DataFrame]] = {}
        self._latest_bars: dict[str, dict[str, pd.DataFrame]] = {}
        self._max_history = max_history

    @property
    def data_source(self) -> AbstractDataSource:
        if self._data_source is None:
            return DataSourceContext.get_data_source()
        return self._data_source

    def on_bar(self, bar: BarEvent) -> None:
        """Called by BarBuilder when a new bar completes.

        Appends the bar to history for HybridDataSource to consume.

        Args:
            bar: Completed bar event.
        """
        symbol = bar.symbol
        freq = bar.freq

        extra = bar_to_dataframe(bar)
        self._append_history(symbol, freq, extra)

        if symbol not in self._latest_bars:
            self._latest_bars[symbol] = {}
        self._latest_bars[symbol][freq] = extra

    def _append_history(self, symbol: str, freq: str, bar_df: pd.DataFrame) -> None:
        key = f"{symbol}_{freq}"
        if key not in self._history:
            self._history[key] = [bar_df]
        else:
            self._history[key].append(bar_df)

    def get_history(self, symbol: str, freq: str = "day") -> pd.DataFrame:
        key = f"{symbol}_{freq}"
        frames = self._history.get(key)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True).tail(self._max_history)

    def get_latest_bar(
        self,
        symbol: str,
        freq: str = "day",
    ) -> pd.DataFrame | None:
        """Get the latest bar for a symbol+freq (used by HybridDataSource)."""
        bars = self._latest_bars.get(symbol)
        if bars is None:
            return None
        return bars.get(freq)

    def clear(self, symbol: str | None = None) -> None:
        if symbol is None:
            self._history.clear()
            self._latest_bars.clear()
        else:
            prefix = f"{symbol}_"
            self._history = {
                k: v for k, v in self._history.items() if not k.startswith(prefix)
            }
            self._latest_bars.pop(symbol, None)
