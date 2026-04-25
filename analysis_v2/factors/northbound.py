"""
北向资金因子模块
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry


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
            
            # NOTE: This diff-based approach cannot distinguish between actual flows
            # and corporate actions (stock splits, bonus shares, etc.).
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
                denominator = hold_amount.abs() + net_buy_estimate.abs()
                denominator = denominator.replace(0, np.nan)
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
