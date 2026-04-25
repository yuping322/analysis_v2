"""
高级因子模块

包含北向资金因子、多因子组合因子、因子动量因子
"""
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide


def _fetch_ohlcv(data_source, symbol, end_date, kwargs):
    count = kwargs.get("count")
    fetch_count = max(count + 50, 100) if count else 100
    return data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq"), count


def _trim_result(result, count):
    if count is not None and count > 0:
        return result.tail(count)
    return result


@FactorRegistry.register("north_net_inflow", aliases=["NORTH_NET_INFLOW"])
class NorthNetInflowFactor(FactorBase):
    name = "north_net_inflow"
    category = "northbound"
    description = "北向资金净流入"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        try:
            count = kwargs.get("count")
            df = self.data_source.get_north_money_holdings(symbol, end_date=end_date)
            if df.empty or "hold_shares" not in df.columns:
                return pd.Series(dtype=float)
            
            result = df["hold_shares"].astype(float).diff()
            if end_date:
                result = result[result.index <= pd.Timestamp(end_date)]
            return _trim_result(result, count)
        except Exception:
            return pd.Series(dtype=float)


@FactorRegistry.register("north_flow_ratio", aliases=["NORTH_FLOW_RATIO"])
class NorthFlowRatioFactor(FactorBase):
    name = "north_flow_ratio"
    category = "northbound"
    description = "北向资金流向比率 = (buy - sell) / (buy + sell)"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        try:
            count = kwargs.get("count")
            north_df = self.data_source.get_north_money_holdings(symbol, end_date=end_date)
            if north_df.empty:
                return pd.Series(dtype=float)
            
            if "hold_amount" in north_df.columns and "hold_shares" in north_df.columns:
                hold_amount = north_df["hold_amount"].astype(float)
                hold_shares = north_df["hold_shares"].astype(float)
                
                ohlcv_count = count + 20 if count else 100
                ohlcv_df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=ohlcv_count, adjust="qfq")
                if ohlcv_df.empty:
                    return pd.Series(dtype=float)
                
                close = ohlcv_df["close"].reindex(north_df.index)
                net_buy_estimate = hold_shares.diff() * close
                denominator = hold_amount + net_buy_estimate.abs()
                result = net_buy_estimate / denominator.replace(0, np.nan)
            else:
                result = pd.Series(np.nan, index=north_df.index)
            
            if end_date:
                result = result[result.index <= pd.Timestamp(end_date)]
            return _trim_result(result, count)
        except Exception:
            return pd.Series(dtype=float)


@FactorRegistry.register("north_momentum", aliases=["NORTH_MOMENTUM"])
class NorthMomentumFactor(FactorBase):
    name = "north_momentum"
    category = "northbound"
    description = "北向资金动量因子（20日）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        try:
            count = kwargs.get("count")
            df = self.data_source.get_north_money_holdings(symbol, end_date=end_date)
            if df.empty or "hold_shares" not in df.columns:
                return pd.Series(dtype=float)
            
            holds = df["hold_shares"].astype(float)
            result = holds.pct_change(periods=20)
            if end_date:
                result = result[result.index <= pd.Timestamp(end_date)]
            return _trim_result(result, count)
        except Exception:
            return pd.Series(dtype=float)


@FactorRegistry.register("north_stock_flow", aliases=["NORTH_STOCK_FLOW"])
class NorthStockFlowFactor(FactorBase):
    name = "north_stock_flow"
    category = "northbound"
    description = "个股北向资金流向（持股市值变化）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        try:
            count = kwargs.get("count")
            df = self.data_source.get_north_money_holdings(symbol, end_date=end_date)
            if df.empty or "hold_amount" not in df.columns:
                return pd.Series(dtype=float)
            
            result = df["hold_amount"].astype(float).diff()
            if end_date:
                result = result[result.index <= pd.Timestamp(end_date)]
            return _trim_result(result, count)
        except Exception:
            return pd.Series(dtype=float)


@FactorRegistry.register("combined_factor", aliases=["COMBINED_FACTOR"])
class CombinedFactor(FactorBase):
    name = "combined_factor"
    category = "multi_factor"
    description = "多因子组合因子"
    
    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        factors: Optional[List[str]] = None,
        weights: Optional[List[float]] = None,
        method: str = "weighted",
        **kwargs
    ) -> pd.Series:
        from .base import FactorRegistry
        
        if factors is None:
            factors = ["rsi_14", "volatility_20", "momentum_10"]
        
        factor_values = {}
        for factor_name in factors:
            factor = FactorRegistry.get(factor_name)
            if factor is not None:
                try:
                    value = factor.compute(symbol, end_date, **kwargs)
                    if isinstance(value, pd.Series) and not value.empty:
                        factor_values[factor_name] = value
                except Exception:
                    pass
        
        if not factor_values:
            return pd.Series(dtype=float)
        
        df_factors = pd.DataFrame(factor_values)
        
        if method == "equal":
            result = df_factors.mean(axis=1)
        elif method == "rank":
            ranked = df_factors.rank(pct=True, axis=0)
            result = ranked.mean(axis=1)
        elif method == "zscore":
            mean_vals = df_factors.expanding(min_periods=2).mean().shift(1)
            std_vals = df_factors.expanding(min_periods=2).std().shift(1)
            standardized = (df_factors - mean_vals) / std_vals.replace(0, np.nan)
            result = standardized.mean(axis=1)
        elif method == "weighted":
            if weights is None:
                weights = [1.0 / len(df_factors.columns)] * len(df_factors.columns)
            
            weights_array = np.array(weights[:len(df_factors.columns)])
            weights_array = weights_array / weights_array.sum()
            
            result = (df_factors * weights_array).sum(axis=1)
        else:
            result = df_factors.mean(axis=1)
        
        count = kwargs.get("count")
        return _trim_result(result, count)


@FactorRegistry.register("factor_momentum", aliases=["FACTOR_MOMENTUM"])
class FactorMomentumFactor(FactorBase):
    name = "factor_momentum"
    category = "momentum"
    description = "因子动量因子"
    
    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        factor_name: str = "rsi_14",
        lookback: int = 20,
        **kwargs
    ) -> pd.Series:
        from .base import FactorRegistry
        
        factor = FactorRegistry.get(factor_name)
        if factor is None:
            return pd.Series(dtype=float)
        
        try:
            count = kwargs.get("count")
            fetch_count = max(lookback + (count or 0) + 50, lookback + 100)
            factor_values = factor.compute(symbol, end_date=end_date, count=fetch_count, **kwargs)
            
            if factor_values.empty:
                return pd.Series(dtype=float)
            
            factor_past = factor_values.shift(lookback)
            
            result = safe_divide(factor_values - factor_past, factor_past.abs())
            result = result.replace([np.inf, -np.inf], np.nan)
            
            return _trim_result(result, count)
        except Exception:
            return pd.Series(dtype=float)
