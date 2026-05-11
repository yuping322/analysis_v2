"""StockFilter — 动态选股，从候选池中按市场条件过滤。

在 scan_pre_market 之前执行，缩小 watchlist 范围。
"""

from __future__ import annotations

import logging

import pandas as pd

from ..data.abstract_data_source import DataSourceContext

logger = logging.getLogger(__name__)


class StockFilter:
    """动态股票过滤器。

    Usage:
        candidates = ["000001.SZ", "600519.SH", ...]
        sf = StockFilter()
        filtered = sf.filter(candidates, min_daily_volume=1e8, max_volatility=0.08)
    """

    def __init__(self, data_source=None):
        self._ds = data_source

    @property
    def _data_source(self):
        if self._ds is None:
            return DataSourceContext.get_data_source()
        return self._ds

    def filter(
        self,
        candidates: list[str],
        min_daily_volume: float | None = None,
        max_daily_volume: float | None = None,
        min_volatility: float | None = None,
        max_volatility: float | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
    ) -> list[str]:
        """按市场条件过滤股票。

        Args:
            candidates: 候选股票列表。
            min_daily_volume: 最小日均成交额（元）。
            max_daily_volume: 最大日均成交额（元）。
            min_volatility: 最小日波动率（如 0.01 = 1%）。
            max_volatility: 最大日波动率（如 0.08 = 8%）。
            min_price: 最低价格。
            max_price: 最高价格。

        Returns:
            过滤后的股票列表。
        """
        if not candidates:
            return []

        ds = self._data_source
        daily = ds.get_stock_daily(candidates, count=20)
        if isinstance(daily, dict):
            daily = pd.concat(
                daily.values(), keys=daily.keys(), names=["symbol", "date"]
            )
            daily = daily.reset_index(level=0).reset_index(drop=True)

        if daily.empty:
            logger.warning("StockFilter: no daily data available")
            return candidates

        filtered = []
        for symbol in candidates:
            try:
                sym_df = (
                    daily[daily["symbol"] == symbol]
                    if "symbol" in daily.columns
                    else daily
                )
                if "symbol" not in daily.columns and isinstance(
                    daily.index, pd.MultiIndex
                ):
                    sym_df = daily.xs(symbol, level=0)
                if sym_df is None or (
                    isinstance(sym_df, pd.DataFrame) and sym_df.empty
                ):
                    filtered.append(symbol)
                    continue

                if isinstance(sym_df, pd.DataFrame):
                    volume = (
                        float(sym_df["amount"].tail(5).mean())
                        if "amount" in sym_df.columns
                        else 0
                    )
                else:
                    volume = 0

                if min_daily_volume is not None and volume < min_daily_volume:
                    continue
                if max_daily_volume is not None and volume > max_daily_volume:
                    continue

                if min_volatility is not None or max_volatility is not None:
                    if isinstance(sym_df, pd.DataFrame) and "close" in sym_df.columns:
                        closes = sym_df["close"].values
                        if len(closes) > 1:
                            returns = pd.Series(closes).pct_change().dropna()
                            vol = float(returns.std())
                            if min_volatility is not None and vol < min_volatility:
                                continue
                            if max_volatility is not None and vol > max_volatility:
                                continue

                if min_price is not None or max_price is not None:
                    if isinstance(sym_df, pd.DataFrame) and "close" in sym_df.columns:
                        last_close = float(sym_df["close"].iloc[-1])
                        if min_price is not None and last_close < min_price:
                            continue
                        if max_price is not None and last_close > max_price:
                            continue

                filtered.append(symbol)
            except Exception as e:
                logger.debug("StockFilter error for %s: %s", symbol, e)
                filtered.append(symbol)

        kept = len(filtered)
        removed = len(candidates) - kept
        logger.info(
            "StockFilter: %d/%d kept (%d removed)", kept, len(candidates), removed
        )
        return filtered
