"""
收益衍生因子

对数收益率、涨跌幅、变化率、反转等
"""
from __future__ import annotations

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result, safe_divide


@FactorRegistry.register("log_return_1", aliases=["LOG_RET_1"])
class LogReturn1Factor(FactorBase):
    name = "log_return_1"
    category = "return_derived"
    description = "日对数收益率"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        ratio = safe_divide(df['close'], df['close'].shift(1))
        ratio = ratio.clip(lower=1e-10, upper=1e10)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.log(ratio)
        return _trim_result(result, count)


@FactorRegistry.register("log_return_5", aliases=["LOG_RET_5"])
class LogReturn5Factor(FactorBase):
    name = "log_return_5"
    category = "return_derived"
    description = "5日对数收益率"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        ratio = safe_divide(df['close'], df['close'].shift(5))
        ratio = ratio.clip(lower=1e-10, upper=1e10)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.log(ratio)
        return _trim_result(result, count)


@FactorRegistry.register("price_change_1", aliases=["PCT_CHANGE_1"])
class PriceChange1Factor(FactorBase):
    name = "price_change_1"
    category = "return_derived"
    description = "1日涨跌幅"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        result = df['close'].pct_change(1, fill_method=None)
        return _trim_result(result, count)


@FactorRegistry.register("price_change_5", aliases=["PCT_CHANGE_5"])
class PriceChange5Factor(FactorBase):
    name = "price_change_5"
    category = "return_derived"
    description = "5日涨跌幅"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        result = df['close'].pct_change(5, fill_method=None)
        return _trim_result(result, count)


@FactorRegistry.register("reversal_10", aliases=["REVERSAL_10"])
class Reversal10Factor(FactorBase):
    name = "reversal_10"
    category = "return_derived"
    description = "10日反转信号（过去10日涨幅的反向）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        ret_10 = safe_divide(df['close'], df['close'].shift(10)) - 1
        result = -ret_10
        return _trim_result(result, count)


@FactorRegistry.register("momentum_acceleration", aliases=["MOM_ACCEL"])
class MomentumAccelerationFactor(FactorBase):
    name = "momentum_acceleration"
    category = "return_derived"
    description = "短期动量与长期动量之差（5日 vs 20日）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        mom_short = safe_divide(df['close'], df['close'].shift(5)) - 1
        mom_long = safe_divide(df['close'], df['close'].shift(20)) - 1
        result = mom_short - mom_long
        return _trim_result(result, count)


@FactorRegistry.register("price_momentum_strength", aliases=["MOM_STRENGTH"])
class PriceMomentumStrengthFactor(FactorBase):
    name = "price_momentum_strength"
    category = "return_derived"
    description = "价格动量强度（20日收益率的绝对值）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        ret_20 = safe_divide(df['close'], df['close'].shift(20)) - 1
        result = ret_20.abs()
        return _trim_result(result, count)
