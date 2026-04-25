"""
价格位置因子

价格在历史区间中的相对位置
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry


def _fetch_ohlcv(self, symbol, end_date, kwargs):
    count = kwargs.get("count")
    fetch_count = max(count + 50, 100) if count else 100
    return self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq"), count


def _trim_result(result, count):
    if count is not None and count > 0:
        return result.tail(count)
    return result


@FactorRegistry.register("percentile_20", aliases=["PERCENTILE_20"])
class Percentile20Factor(FactorBase):
    name = "percentile_20"
    category = "price_position"
    description = "20日价格分位数（当前价格在20日区间中的位置）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        
        def _percentile(x):
            if x.max() == x.min():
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        
        def _percentile(x):
            if x.max() == x.min():
                return 0.5
            return (x[-1] - x.min()) / (x.max() - x.min())
        
        result = df['close'].rolling(window=60).apply(_percentile, raw=True)
        return _trim_result(result, count)


@FactorRegistry.register("percentile_60", aliases=["PERCENTILE_60"])
class Percentile60Factor(FactorBase):
    name = "percentile_60"
    category = "price_position"
    description = "60日价格分位数"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        
        def _percentile(x):
            clean = x.dropna()
            if len(clean) == 0 or clean.nunique() <= 1:
                return 0.5
            return (x.iloc[-1] - x.min()) / (x.max() - x.min())
        
        result = df['close'].rolling(window=60).apply(_percentile, raw=False)
        return _trim_result(result, count)


@FactorRegistry.register("distance_to_high_20", aliases=["DIST_HIGH_20"])
class DistanceToHigh20Factor(FactorBase):
    name = "distance_to_high_20"
    category = "price_position"
    description = "距离20日高点的幅度"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        
        high_20 = df['high'].rolling(window=20).max()
        result = (high_20 - df['close']) / high_20
        return _trim_result(result, count)


@FactorRegistry.register("distance_to_low_20", aliases=["DIST_LOW_20"])
class DistanceToLow20Factor(FactorBase):
    name = "distance_to_low_20"
    category = "price_position"
    description = "距离20日低点的幅度"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        
        low_20 = df['low'].rolling(window=20).min()
        result = (df['close'] - low_20) / low_20
        return _trim_result(result, count)


@FactorRegistry.register("breakout_strength_20", aliases=["BREAKOUT_STRENGTH_20"])
class BreakoutStrength20Factor(FactorBase):
    name = "breakout_strength_20"
    category = "price_position"
    description = "ATR归一化突破强度"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        
        def _max_dd(x):
            cummax = np.maximum.accumulate(x)
            dd = (x - cummax) / cummax
            return dd.min()
        
        result = df['close'].rolling(window=20).apply(_max_dd, raw=True)
        return _trim_result(result, count)
