"""
趋势效率因子

效率比率、KAMA偏离、均线排列等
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


@FactorRegistry.register("efficiency_ratio_20", aliases=["ER_20"])
class EfficiencyRatio20Factor(FactorBase):
    name = "efficiency_ratio_20"
    category = "trend_efficiency"
    description = "20日趋势效率（1=完美单边趋势，0=纯震荡）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        
        price_change = (df['close'] - df['close'].shift(20)).abs()
        total_movement = df['close'].diff().abs().rolling(window=20).sum()
        result = price_change / (total_movement + 1e-12)
        return _trim_result(result, count)


@FactorRegistry.register("kama_ratio_20", aliases=["KAMA_RATIO_20"])
class KAMARatio20Factor(FactorBase):
    name = "kama_ratio_20"
    category = "trend_efficiency"
    description = "价格相对KAMA的偏离度"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        
        kama = _kama(df['close'], 20)
        result = df['close'] / kama - 1
        return _trim_result(result, count)


@FactorRegistry.register("ma_multi_align", aliases=["MA_MULTI_ALIGN"])
class MAMultiAlignFactor(FactorBase):
    name = "ma_multi_align"
    category = "trend_efficiency"
    description = "均线多头排列强度（5>10>20>60）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        
        from ..indicators import ma
        ma5 = ma(df['close'], 5)
        ma10 = ma(df['close'], 10)
        ma20 = ma(df['close'], 20)
        ma60 = ma(df['close'], 60)
        
        score = pd.Series(0, index=df.index, dtype=float)
        score += (ma5 > ma10).astype(float)
        score += (ma10 > ma20).astype(float)
        score += (ma20 > ma60).astype(float)
        result = score / 3.0
        return _trim_result(result, count)


def _kama(close: pd.Series, period: int = 20) -> pd.Series:
    """
    Kaufman Adaptive Moving Average
    """
    change = (close - close.shift(period)).abs()
    volatility = close.diff().abs().rolling(window=period).sum()
    efficiency_ratio = change / (volatility + 1e-12)
    
    fast_sc = 2 / (2 + 1)
    slow_sc = 2 / (30 + 1)
    smoothing = efficiency_ratio * (fast_sc - slow_sc) + slow_sc
    smoothing_sq = smoothing ** 2
    
    kama = pd.Series(np.nan, index=close.index)
    kama.iloc[period - 1] = close.iloc[period - 1]
    
    for i in range(period, len(close)):
        kama.iloc[i] = kama.iloc[i - 1] + smoothing_sq.iloc[i] * (close.iloc[i] - kama.iloc[i - 1])
    
    return kama
