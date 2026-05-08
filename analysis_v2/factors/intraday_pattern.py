"""
日内模式/周期性因子
包括开盘收益率、收盘收益率、日内反转和午间收益等因子。
"""
from __future__ import annotations


from typing import Optional
import logging
import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric

logger = logging.getLogger(__name__)


@FactorRegistry.register("opening_return", aliases=["open_ret", "开盘收益率"])
class OpeningReturnFactor(FactorBase):
    """开盘收益率因子：衡量开盘价相对于前一日收盘价的变化。

    Opening Return = (first_bar_open - prev_close) / prev_close
    """

    name = "opening_return"
    category = "intraday"
    description = "开盘收益率，(首根K线开盘价 - 前一日收盘价) / 前一日收盘价"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "open" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        first_open = float(df["open"].iloc[0])

        if "prev_close" in df.columns:
            prev_close = float(df["prev_close"].iloc[0])
        else:
            prev_close = self._get_prev_close(symbol, date_str)

        if abs(prev_close) < 1e-12 or np.isnan(prev_close):
            return pd.Series(dtype=float)

        opening_ret = (first_open - prev_close) / prev_close
        return pd.Series([opening_ret], index=[pd.Timestamp(date_str)])

    def _get_prev_close(self, symbol: str, date_str: str) -> float:
        try:
            prev_date = pd.Timestamp(date_str) - pd.DateOffset(days=1)
            while prev_date.dayofweek >= 5:
                prev_date = prev_date - pd.DateOffset(days=1)
            prev_df = self.data_source.get_stock_daily(
                symbol, end_date=prev_date.strftime("%Y-%m-%d"), count=1, adjust="qfq"
            )
            if not prev_df.empty:
                return float(prev_df["close"].iloc[-1])
        except Exception as e:
            logger.warning(f"get_prev_close failed for {symbol}: {e}")
        return np.nan


@FactorRegistry.register("closing_return", aliases=["close_ret", "收盘收益率"])
class ClosingReturnFactor(FactorBase):
    """收盘收益率因子：衡量收盘价相对于开盘价的变化。

    Closing Return = (last_bar_close - first_bar_open) / first_bar_open
    """

    name = "closing_return"
    category = "intraday"
    description = "收盘收益率，(最后一根K线收盘价 - 首根K线开盘价) / 首根K线开盘价"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "open" not in df.columns or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        first_open = float(df["open"].iloc[0])
        last_close = float(df["close"].iloc[-1])

        if abs(first_open) < 1e-12:
            return pd.Series(dtype=float)

        closing_ret = (last_close - first_open) / first_open
        return pd.Series([closing_ret], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("intraday_reversal", aliases=["intraday_rev", "日内反转"])
class IntradayReversalFactor(FactorBase):
    """日内反转因子：衡量价格从日内中位价的回归程度。

    Intraday Reversal = (close - median_intraday_price) / median_intraday_price
    正值表示价格高于日内中位，负值表示价格低于日内中位。
    """

    name = "intraday_reversal"
    category = "intraday"
    description = "日内反转指标，(收盘价 - 日内中位价) / 日内中位价"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        last_close = float(df["close"].iloc[-1])

        median_price = float(df["close"].median())
        if abs(median_price) < 1e-12:
            return pd.Series(dtype=float)

        reversal = (last_close - median_price) / median_price
        return pd.Series([reversal], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("midday_return", aliases=["midday_ret", "午间收益"])
class MiddayReturnFactor(FactorBase):
    """午间收益因子：衡量中国股市午休前后（11:30 至 13:00）的价格变化。

    计算 11:30 收盘价到 13:00 后第一根K线开盘价之间的收益率。
    反映午休效应（lunch break effect）。
    """

    name = "midday_return"
    category = "intraday"
    description = "午间收益率，衡量11:30至13:00午休前后的价格变化"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()

        morning_cutoff = pd.Timestamp(date_str).replace(hour=11, minute=30, second=0)
        afternoon_start = pd.Timestamp(date_str).replace(hour=13, minute=0, second=0)

        morning_bars = df[df.index <= morning_cutoff]
        afternoon_bars = df[df.index >= afternoon_start]

        if morning_bars.empty or afternoon_bars.empty:
            return pd.Series(dtype=float)

        last_morning_close = float(morning_bars["close"].iloc[-1])
        first_afternoon_open = float(afternoon_bars["open"].iloc[0])

        if abs(last_morning_close) < 1e-12:
            return pd.Series(dtype=float)

        midday_ret = (first_afternoon_open - last_morning_close) / last_morning_close
        return pd.Series([midday_ret], index=[pd.Timestamp(date_str)])
