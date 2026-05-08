"""
日内收益率分布形态因子
包括峰度、涨跌区间比、上涨下跌比和肥尾比率。
"""
from __future__ import annotations


from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric


@FactorRegistry.register("intraday_kurtosis", aliases=["intraday_kurt", "日内峰度"])
class IntradayKurtosisFactor(FactorBase):
    """日内峰度因子：5分钟收益率的峰度，衡量分布的厚尾程度。"""

    name = "intraday_kurtosis"
    category = "intraday"
    description = "5分钟收益率的峰度 (Kurtosis)，衡量收益率分布的厚尾程度"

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
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 4:
            return pd.Series(dtype=float)

        kurt = float(stats.kurtosis(returns, fisher=True))
        return pd.Series([kurt], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("return_range_ratio", aliases=["rr_ratio", "涨跌区间比"])
class ReturnRangeRatioFactor(FactorBase):
    """涨跌区间比因子：日内价格波动区间中上涨部分占比。

    RR_Ratio = (max(close) - min(close)) / (max(high) - min(low))
    值越接近1表示价格几乎覆盖了全天的高低点区间。
    """

    name = "return_range_ratio"
    category = "intraday"
    description = "涨跌区间比 (Return Range Ratio)，收盘价波动范围占全天高低点范围的比例"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        has_close = "close" in df.columns
        has_high_low = "high" in df.columns and "low" in df.columns

        if not has_close or not has_high_low:
            return pd.Series(dtype=float)

        df = df.sort_index()

        price_range = float(df["high"].max() - df["low"].min())
        if abs(price_range) < 1e-12:
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        close_range = float(df["close"].max() - df["close"].min())
        ratio = close_range / price_range
        return pd.Series([ratio], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("up_down_ratio", aliases=["up_down", "上涨下跌比"])
class UpDownRatioFactor(FactorBase):
    """上涨下跌比因子：5分钟正收益次数与负收益次数之比。

    UD_Ratio = count(returns > 0) / count(returns < 0)
    大于1表示上涨次数多于下跌次数。
    """

    name = "up_down_ratio"
    category = "intraday"
    description = "上涨下跌比 (Up/Down Ratio)，5分钟正收益次数与负收益次数之比"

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
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 2:
            return pd.Series(dtype=float)

        up_count = int((returns > 0).sum())
        down_count = int((returns < 0).sum())

        if down_count == 0:
            if up_count == 0:
                return pd.Series([1.0], index=[pd.Timestamp(date_str)])
            return pd.Series([float("inf")], index=[pd.Timestamp(date_str)])

        ratio = up_count / down_count
        return pd.Series([ratio], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("tail_ratio", aliases=["tail_index", "肥尾比率"])
class TailRatioFactor(FactorBase):
    """肥尾比率因子：衡量收益率分布两尾的不对称性。

    Tail_Ratio = |percentile(0.95)| / |percentile(0.05)|
    大于1表示右尾更厚，小于1表示左尾更厚。
    """

    name = "tail_ratio"
    category = "intraday"
    description = "肥尾比率 (Tail Ratio)，95分位绝对值与5分位绝对值之比，衡量尾部不对称性"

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
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 20:
            return pd.Series(dtype=float)

        q95 = float(np.percentile(returns, 95))
        q05 = float(np.percentile(returns, 5))

        if abs(q05) < 1e-12:
            if abs(q95) < 1e-12:
                return pd.Series([1.0], index=[pd.Timestamp(date_str)])
            return pd.Series([float("inf")], index=[pd.Timestamp(date_str)])

        ratio = abs(q95) / abs(q05)
        return pd.Series([ratio], index=[pd.Timestamp(date_str)])
