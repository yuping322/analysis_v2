"""
高阶波动率因子

Parkinson、Garman-Klass 等高效波动率估计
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


@FactorRegistry.register("atr_norm", aliases=["ATR_NORM"])
class ATRNormFactor(FactorBase):
    name = "atr_norm"
    category = "volatility"
    description = "ATR标准化（ATR相对价格水平）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        
        from ..indicators import atr
        atr_val = atr(df['high'], df['low'], df['close'], 14)
        result = atr_val / df['close']
        return _trim_result(result, count)


@FactorRegistry.register("parkinson_vol_20", aliases=["PARKINSON_VOL_20"])
class ParkinsonVol20Factor(FactorBase):
    name = "parkinson_vol_20"
    category = "volatility"
    description = "Parkinson波动率（基于高低价的高效波动率估计）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        
        log_hl = np.log(df['high'] / df['low']) ** 2
        result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)
        return _trim_result(result, count)


@FactorRegistry.register("garman_klass_vol_20", aliases=["GARMAN_KLASS_VOL_20"])
class GarmanKlassVol20Factor(FactorBase):
    name = "garman_klass_vol_20"
    category = "volatility"
    description = "Garman-Klass波动率（基于OHLC的高效波动率估计）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        
        log_hl = np.log(df['high'] / df['low']) ** 2
        log_co = np.log(df['close'] / df['open']) ** 2
        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        result = np.sqrt(gk.rolling(window=20).mean()) * np.sqrt(252)
        return _trim_result(result, count)


@FactorRegistry.register("downside_risk", aliases=["DOWNSIDE_RISK"])
class DownsideRiskFactor(FactorBase):
    name = "downside_risk"
    category = "volatility"
    description = "下行风险（仅计算负收益的标准差）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        
        returns = np.log(df['close'] / df['close'].shift(1))
        downside_returns = returns.clip(upper=0)
        result = downside_returns.rolling(window=20).std() * np.sqrt(252)
        return _trim_result(result, count)


@FactorRegistry.register("var_95_20", aliases=["VAR_95_20"])
class VaR95_20Factor(FactorBase):
    name = "var_95_20"
    category = "volatility"
    description = "20日95% VaR（在险价值）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        
        returns = np.log(df['close'] / df['close'].shift(1))
        result = returns.rolling(window=20).quantile(0.05)
        return _trim_result(result, count)
