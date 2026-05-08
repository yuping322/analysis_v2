"""
资金流因子

CMF、Force Index、VWMA、OBV斜率等量价结合因子
"""
from __future__ import annotations

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result, safe_divide


@FactorRegistry.register("cmf_20", aliases=["CMF_20", "cmf"])
class CMF20Factor(FactorBase):
    name = "cmf_20"
    category = "money_flow"
    description = "Chaikin Money Flow（20日资金流向）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        hl = df['high'] - df['low']
        hl = hl.replace(0, np.nan)
        mfm = ((df['close'] - df['low']) - (df['high'] - df['close'])) / hl
        mfv = mfm * df['volume']
        
        vol_sum = df['volume'].rolling(window=20).sum()
        vol_sum_safe = vol_sum.replace(0, np.nan)
        cmf = mfv.rolling(window=20).sum() / vol_sum_safe
        return _trim_result(cmf, count)


@FactorRegistry.register("force_index", aliases=["FORCE_INDEX"])
class ForceIndexFactor(FactorBase):
    name = "force_index"
    category = "money_flow"
    description = "强力指数（价格变化方向与成交量的结合）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        result = (df['close'] - df['close'].shift(1)) * df['volume']
        return _trim_result(result, count)


@FactorRegistry.register("force_index_ma", aliases=["FORCE_INDEX_MA"])
class ForceIndexMAFactor(FactorBase):
    name = "force_index_ma"
    category = "money_flow"
    description = "强力指数均线（13日EMA平滑）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        fi = (df['close'] - df['close'].shift(1)) * df['volume']
        result = fi.ewm(span=13, adjust=False).mean()
        return _trim_result(result, count)


@FactorRegistry.register("vwma_20", aliases=["VWMA_20"])
class VWMA20Factor(FactorBase):
    name = "vwma_20"
    category = "money_flow"
    description = "20日成交量加权移动平均"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        from ..indicators import vwma
        result = vwma(df['close'], df['volume'], 20)
        return _trim_result(result, count)


@FactorRegistry.register("price_vwma_ratio", aliases=["PRICE_VWMA_RATIO"])
class PriceVWMARatioFactor(FactorBase):
    name = "price_vwma_ratio"
    category = "money_flow"
    description = "价格相对VWMA的偏离度"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        from ..indicators import vwma
        vwma_val = vwma(df['close'], df['volume'], 20)
        result = safe_divide(df['close'], vwma_val) - 1
        return _trim_result(result, count)


@FactorRegistry.register("obv_slope", aliases=["OBV_SLOPE"])
class OBVSlopeFactor(FactorBase):
    name = "obv_slope"
    category = "money_flow"
    description = "OBV近5日斜率（变化量）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        from ..indicators import obv
        obv_val = obv(df['close'], df['volume'])
        result = obv_val - obv_val.shift(5)
        return _trim_result(result, count)
