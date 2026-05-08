"""
趋势效率因子

效率比率、KAMA偏离、均线排列等
"""
from __future__ import annotations

from typing import Optional
import logging
import pandas as pd
import numpy as np
from numba import njit

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result

logger = logging.getLogger(__name__)


@FactorRegistry.register("efficiency_ratio_20", aliases=["ER_20"])
class EfficiencyRatio20Factor(FactorBase):
    name = "efficiency_ratio_20"
    category = "trend_efficiency"
    description = "20日趋势效率（1=完美单边趋势，0=纯震荡）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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


@njit
def _kama_numba(close_arr: np.ndarray, period: int) -> np.ndarray:
    n = len(close_arr)
    kama = np.full(n, np.nan)
    
    change = np.abs(close_arr[period:] - close_arr[:n-period])
    
    volatility = np.zeros(n)
    for i in range(1, n):
        volatility[i] = volatility[i-1] + np.abs(close_arr[i] - close_arr[i-1])
    vol_diff = volatility[period:] - volatility[:n-period]
    
    er = change / (vol_diff + 1e-12)
    fast_sc = 2.0 / 3.0
    slow_sc = 2.0 / 31.0
    smoothing = er * (fast_sc - slow_sc) + slow_sc
    smoothing_sq = smoothing * smoothing
    
    kama[period - 1] = close_arr[period - 1]
    for i in range(period, n):
        kama[i] = kama[i-1] + smoothing_sq[i-period] * (close_arr[i] - kama[i-1])
    
    return kama


def _kama(close: pd.Series, period: int = 20) -> pd.Series:
    """
    Kaufman Adaptive Moving Average (numba accelerated)
    """
    import logging
    logger = logging.getLogger(__name__)
    
    try:
        result = _kama_numba(close.values.astype(float), period)
        if not isinstance(result, np.ndarray) or result.size == 0:
            logger.debug("KAMA: numba returned invalid result, using pure Python fallback")
            result = _kama_python(close.values, period)
    except Exception as e:
        logger.debug("KAMA: numba unavailable: %s, using pure Python fallback", e)
        result = _kama_python(close.values, period)
    
    return pd.Series(result, index=close.index)


def _kama_python(close: np.ndarray, period: int) -> np.ndarray:
    """
    Pure Python fallback for KAMA when numba is unavailable.
    """
    n = len(close)
    kama = np.full(n, np.nan)

    change = np.abs(close[period:] - close[:n-period])

    volatility = np.zeros(n)
    for i in range(1, n):
        volatility[i] = volatility[i-1] + np.abs(close[i] - close[i-1])
    vol_diff = volatility[period:] - volatility[:n-period]

    er = change / (vol_diff + 1e-12)
    fast_sc = 2.0 / 3.0
    slow_sc = 2.0 / 31.0
    smoothing = er * (fast_sc - slow_sc) + slow_sc
    smoothing_sq = smoothing * smoothing

    kama[period - 1] = close[period - 1]
    for i in range(period, n):
        kama[i] = kama[i-1] + smoothing_sq[i-period] * (close[i] - kama[i-1])

    return kama
