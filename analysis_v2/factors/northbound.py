"""
北向资金因子模块

注意: akshare 北向资金数据(stock_hsgt_individual_em)自2024-08-16起停更，
如需最新数据需使用 jk2bt 或其他商业数据源。
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result

STALE_DATA_DATE = pd.Timestamp("2024-08-16")


def _check_data_freshness(df: pd.DataFrame, factor_name: str) -> None:
    """检查数据是否过时并在需要时发出警告"""
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return
    latest_date = df.index.max()
    if latest_date <= STALE_DATA_DATE:
        import warnings
        warnings.warn(
            f"{factor_name}: 北向资金数据已停更于 {STALE_DATA_DATE.date()}，"
            f"最新数据日期为 {latest_date.date()}。如需最新数据，请使用 jk2bt 或其他商业数据源。",
            UserWarning,
            stacklevel=4
        )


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
            
            _check_data_freshness(df, "north_net_inflow")
            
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
            
            _check_data_freshness(north_df, "north_flow_ratio")
            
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
            
            _check_data_freshness(df, "north_momentum")
            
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
            
            _check_data_freshness(df, "north_stock_flow")
            
            result = df["hold_amount"].astype(float).diff()
            if end_date:
                result = result[result.index <= pd.Timestamp(end_date)]
            return _trim_result(result, count)
        except Exception:
            return pd.Series(dtype=float)
