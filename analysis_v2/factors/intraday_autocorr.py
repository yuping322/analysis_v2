"""
日内自相关/持续性因子

基于5分钟级别的分时数据，计算收益率自相关、波动率持续性、
均值回复半衰期以及日内价格位置等特征因子。
"""
from __future__ import annotations


from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric


@FactorRegistry.register("return_autocorr", aliases=["ret_ac1", "收益率自相关"])
class ReturnAutocorrFactor(FactorBase):
    """5分钟收益率滞后1阶自相关系数，衡量短期动量/反转效应。"""

    name = "return_autocorr"
    category = "intraday"
    description = "5分钟收益率滞后1阶自相关系数 (Lag-1 Autocorrelation of Returns)"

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
        if len(returns) < 3:
            return pd.Series(dtype=float)

        autocorr = returns.autocorr(lag=1)
        if np.isnan(autocorr):
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        return pd.Series([autocorr], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("abs_return_autocorr", aliases=["abs_ret_ac1", "绝对收益自相关"])
class AbsReturnAutocorrFactor(FactorBase):
    """绝对收益率滞后1阶自相关系数，衡量波动率持续性。"""

    name = "abs_return_autocorr"
    category = "intraday"
    description = "绝对收益率滞后1阶自相关系数 (Lag-1 Autocorrelation of Absolute Returns)"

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
        abs_returns = returns.abs()
        if len(abs_returns) < 3:
            return pd.Series(dtype=float)

        autocorr = abs_returns.autocorr(lag=1)
        if np.isnan(autocorr):
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        return pd.Series([autocorr], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("volatility_clustering", aliases=["vol_cluster", "波动率聚类"])
class VolatilityClusteringFactor(FactorBase):
    """平方收益率滞后1阶自相关系数，衡量波动率聚类效应。"""

    name = "volatility_clustering"
    category = "intraday"
    description = "平方收益率滞后1阶自相关系数 (Lag-1 Autocorrelation of Squared Returns)"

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
        squared_returns = returns ** 2
        if len(squared_returns) < 3:
            return pd.Series(dtype=float)

        autocorr = squared_returns.autocorr(lag=1)
        if np.isnan(autocorr):
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        return pd.Series([autocorr], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("half_life", aliases=["mean_rev_halflife", "均值回复半衰期"])
class HalfLifeFactor(FactorBase):
    """基于AR(1)系数估计均值回复半衰期。HL = -log(2) / log(phi)。"""

    name = "half_life"
    category = "intraday"
    description = "均值回复半衰期 (Mean Reversion Half-Life from AR(1) Coefficient)"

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
        if len(returns) < 3:
            return pd.Series(dtype=float)

        y = returns.iloc[1:].values
        x = returns.iloc[:-1].values

        x_mean = np.mean(x)
        y_mean = np.mean(y)
        numerator = np.sum((x - x_mean) * (y - y_mean))
        denominator = np.sum((x - x_mean) ** 2)

        if denominator == 0:
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        phi = numerator / denominator

        if phi <= 0 or phi >= 1:
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        half_life = -np.log(2) / np.log(phi)
        if np.isnan(half_life) or np.isinf(half_life):
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        return pd.Series([half_life], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("intraday_high_low_ratio", aliases=["intraday_hl_ratio", "日内高低点比"])
class HighLowRatioFactor(FactorBase):
    """日内最高价与最低价之比，衡量日内波动幅度扩张程度。"""

    name = "intraday_high_low_ratio"
    category = "intraday"
    description = "日内最高价/最低价 (High/Low Ratio Across Intraday Bars)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "high" not in df.columns or "low" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        max_high = df["high"].max()
        min_low = df["low"].min()

        if min_low == 0 or np.isnan(max_high) or np.isnan(min_low):
            return pd.Series(dtype=float)

        hl_ratio = max_high / min_low

        return pd.Series([hl_ratio], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("open_to_high_low", aliases=["open_hl_pos", "开盘相对位置"])
class OpenToHighLowFactor(FactorBase):
    """开盘价在日内波动区间中的相对位置。(open - min(low)) / (max(high) - min(low))。"""

    name = "open_to_high_low"
    category = "intraday"
    description = "开盘价在日内波动区间中的相对位置 (Open Position Within Intraday Range)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "open" not in df.columns or "high" not in df.columns or "low" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        open_price = df["open"].iloc[0]
        max_high = df["high"].max()
        min_low = df["low"].min()

        range_val = max_high - min_low
        if range_val == 0 or np.isnan(open_price) or np.isnan(max_high) or np.isnan(min_low):
            return pd.Series([0.5], index=[pd.Timestamp(date_str)])

        position = (open_price - min_low) / range_val

        return pd.Series([position], index=[pd.Timestamp(date_str)])
