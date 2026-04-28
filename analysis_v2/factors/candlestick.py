"""
K线特征因子

基于OHLC计算的单日K线特征
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result


@FactorRegistry.register("body_ratio", aliases=["BODY_RATIO"])
class BodyRatioFactor(FactorBase):
    name = "body_ratio"
    category = "candlestick"
    description = "K线实体强度（实体占日内振幅的比例）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 500) if count else 500
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        body = df['close'] - df['open']
        amplitude = df['high'] - df['low']
        amplitude = amplitude.where(amplitude > 0, np.nan)
        result = body / amplitude
        return _trim_result(result, count)


@FactorRegistry.register("upper_shadow_ratio", aliases=["UPPER_SHADOW_RATIO"])
class UpperShadowRatioFactor(FactorBase):
    name = "upper_shadow_ratio"
    category = "candlestick"
    description = "上影线比例（上影线占日内振幅的比例）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 500) if count else 500
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        upper_shadow = df['high'] - df[['open', 'close']].max(axis=1)
        amplitude = df['high'] - df['low']
        amplitude = amplitude.where(amplitude > 0, np.nan)
        result = upper_shadow / amplitude
        return _trim_result(result, count)


@FactorRegistry.register("lower_shadow_ratio", aliases=["LOWER_SHADOW_RATIO"])
class LowerShadowRatioFactor(FactorBase):
    name = "lower_shadow_ratio"
    category = "candlestick"
    description = "下影线比例（下影线占日内振幅的比例）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 500) if count else 500
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        lower_shadow = df[['open', 'close']].min(axis=1) - df['low']
        amplitude = df['high'] - df['low']
        amplitude = amplitude.where(amplitude > 0, np.nan)
        result = lower_shadow / amplitude
        return _trim_result(result, count)


@FactorRegistry.register("close_location_value", aliases=["CLV", "close_location_value"])
class CloseLocationValueFactor(FactorBase):
    name = "close_location_value"
    category = "candlestick"
    description = "收盘位于日内区间的位置（0=最低，1=最高）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 500) if count else 500
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        amplitude = df['high'] - df['low']
        amplitude = amplitude.where(amplitude > 0, np.nan)
        result = (df['close'] - df['low']) / amplitude
        return _trim_result(result, count)


@FactorRegistry.register("high_low_ratio", aliases=["HIGH_LOW_RATIO"])
class HighLowRatioFactor(FactorBase):
    name = "high_low_ratio"
    category = "candlestick"
    description = "日内波幅（最高价/最低价 - 1）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 500) if count else 500
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        result = df['high'] / df['low'] - 1
        return _trim_result(result, count)


@FactorRegistry.register("close_open_ratio", aliases=["CLOSE_OPEN_RATIO"])
class CloseOpenRatioFactor(FactorBase):
    name = "close_open_ratio"
    category = "candlestick"
    description = "收盘/开盘比（收盘价相对开盘价的变化）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 500) if count else 500
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        result = df['close'] / df['open'] - 1
        return _trim_result(result, count)
