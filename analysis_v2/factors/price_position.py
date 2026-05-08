"""
价格位置因子

价格在历史区间中的相对位置
"""
from __future__ import annotations

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result


@FactorRegistry.register("percentile_20", aliases=["PERCENTILE_20"])
class Percentile20Factor(FactorBase):
    name = "percentile_20"
    category = "price_position"
    description = "20日价格分位数（当前价格在20日区间中的位置）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        def _percentile(x):
            clean = x[~np.isnan(x)]
            if len(clean) == 0 or np.isclose(clean.min(), clean.max()):
                return 0.5
            return (x[-1] - x.min()) / (x.max() - x.min())

        result = df['close'].rolling(window=20).apply(_percentile, raw=True)
        return _trim_result(result, count)


@FactorRegistry.register("percentile_60", aliases=["PERCENTILE_60"])
class Percentile60Factor(FactorBase):
    name = "percentile_60"
    category = "price_position"
    description = "60日价格分位数"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        def _percentile(x):
            clean = x[~np.isnan(x)]
            if len(clean) == 0 or np.isclose(clean.min(), clean.max()):
                return 0.5
            return (x[-1] - x.min()) / (x.max() - x.min())

        result = df['close'].rolling(window=60).apply(_percentile, raw=True)
        return _trim_result(result, count)


@FactorRegistry.register("distance_to_high_20", aliases=["DIST_HIGH_20"])
class DistanceToHigh20Factor(FactorBase):
    name = "distance_to_high_20"
    category = "price_position"
    description = "距离20日高点的幅度"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        high_20 = df['high'].rolling(window=20).max()
        high_20_safe = high_20.replace(0, np.nan)
        result = (high_20 - df['close']) / high_20_safe
        return _trim_result(result, count)


@FactorRegistry.register("distance_to_low_20", aliases=["DIST_LOW_20"])
class DistanceToLow20Factor(FactorBase):
    name = "distance_to_low_20"
    category = "price_position"
    description = "距离20日低点的幅度"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        low_20 = df['low'].rolling(window=20).min()
        low_20_safe = low_20.replace(0, np.nan)
        result = (df['close'] - low_20) / low_20_safe
        return _trim_result(result, count)


@FactorRegistry.register("breakout_strength_20", aliases=["BREAKOUT_STRENGTH_20"])
class BreakoutStrength20Factor(FactorBase):
    name = "breakout_strength_20"
    category = "price_position"
    description = "ATR归一化突破强度"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        from ..indicators import atr
        prev_high_20 = df['high'].shift(1).rolling(window=20).max()
        atr_val = atr(df['high'], df['low'], df['close'], 14)
        result = (df['close'] - prev_high_20) / (atr_val + 1e-12)
        return _trim_result(result, count)


@FactorRegistry.register("max_drawdown_20", aliases=["MAX_DRAWDOWN_20"])
class MaxDrawdown20Factor(FactorBase):
    name = "max_drawdown_20"
    category = "price_position"
    description = "20日最大回撤"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        def _max_dd(x):
            cummax = np.maximum.accumulate(x)
            dd = np.where(cummax == 0, 0.0, (x - cummax) / cummax)
            return dd.min()
        
        result = df['close'].rolling(window=20).apply(_max_dd, raw=True)
        return _trim_result(result, count)
