"""
量价因子（扩展）

成交量Z值、量比等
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


@FactorRegistry.register("volume_zscore_20", aliases=["VOL_ZSCORE_20"])
class VolumeZScore20Factor(FactorBase):
    name = "volume_zscore_20"
    category = "volume"
    description = "成交量Z-Score（相对20日均量的标准差倍数）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        
        vol_mean = df['volume'].rolling(window=20).mean()
        vol_std = df['volume'].rolling(window=20).std()
        result = (df['volume'] - vol_mean) / (vol_std + 1e-12)
        return _trim_result(result, count)


@FactorRegistry.register("volume_ma_ratio", aliases=["VOL_MA_RATIO"])
class VolumeMARatioFactor(FactorBase):
    name = "volume_ma_ratio"
    category = "volume"
    description = "当日量能vs近期均量（10日）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        
        vol_ma = df['volume'].rolling(window=10).mean()
        result = df['volume'] / (vol_ma + 1e-12)
        return _trim_result(result, count)
