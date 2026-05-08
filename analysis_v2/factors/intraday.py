"""
日内高频特征因子
"""
from __future__ import annotations


from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric


@FactorRegistry.register("realized_volatility", aliases=["realized_vol", "已实现波动率"])
class RealizedVolatilityFactor(FactorBase):
    """已实现波动率因子：基于日内 5 分钟收益率平方和计算。"""

    name = "realized_volatility"
    category = "intraday"
    description = "基于日内 5 分钟收益率计算的已实现波动率 (Realized Volatility)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        # 获取分时数据 (由于 AKShare 每次获取一天的分时，我们根据 end_date 获取)
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        
        # 为了获取序列，可能需要循环获取多天，但这里简化为只算一天的快照
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        # 计算日内收益率
        df = df.sort_index()
        intraday_returns = df["close"].pct_change(fill_method=None).dropna()
        
        # 修复：当数据不足时返回 NaN 而不是 0
        if len(intraday_returns) < 2:
            return pd.Series([np.nan], index=[pd.Timestamp(date_str)])
        
        # RV = sqrt(sum(r^2)), annualized for ~48 bars per day
        rv = np.sqrt(np.sum(intraday_returns**2)) * np.sqrt(252 * 48)
        
        return pd.Series([rv], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("intraday_skewness", aliases=["intraday_skew", "日内偏度"])
class IntradaySkewnessFactor(FactorBase):
    """日内收益率偏度因子：衡量日内价格变动的不对称性。"""

    name = "intraday_skewness"
    category = "intraday"
    description = "基于日内 5 分钟收益率计算的偏度 (Skewness)"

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
        intraday_returns = df["close"].pct_change(fill_method=None).dropna()
        if len(intraday_returns) < 10:
            return pd.Series(dtype=float)
            
        skew = intraday_returns.skew()
        
        return pd.Series([skew], index=[pd.Timestamp(date_str)])
