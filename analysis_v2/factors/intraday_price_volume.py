"""
日内量价协同因子

基于 5 分钟级别的分时数据，计算价格与成交量的协同特征。
"""
from __future__ import annotations


from typing import Optional

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric


@FactorRegistry.register("vwap_deviation", aliases=["vwap_dev", "量价偏离"])
class VWAPDeviationFactor(FactorBase):
    """VWAP 偏离度因子：衡量收盘价与日内成交量加权平均价的偏离程度。"""

    name = "vwap_deviation"
    category = "intraday"
    description = "收盘价与 VWAP 的偏离度 (Close - VWAP) / VWAP"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        required_cols = {"close", "volume"}
        if not required_cols.issubset(df.columns):
            return pd.Series(dtype=float)

        df = df.sort_index()
        total_pv = (df["close"] * df["volume"]).sum()
        total_v = df["volume"].sum()

        if total_v == 0:
            return pd.Series(dtype=float)

        vwap = total_pv / total_v
        close = df["close"].iloc[-1]
        deviation = (close - vwap) / vwap

        return pd.Series([deviation], index=[pd.Timestamp(date_str)])


# (已删除) price_impact 与 amihud_illiquidity 完全重复，统一使用 amihud_illiquidity
# @FactorRegistry.register("price_impact", aliases=["price_impact_coef", "价格冲击系数"])
# class PriceImpactFactor(FactorBase):
#     """价格冲击系数因子：衡量单位成交量对价格变动的冲击程度。"""
# 
#     name = "price_impact"
#     category = "intraday"
#     description = "每根 K 线 |收益率| / 成交量的均值，反映成交量对价格的冲击"
# 
#     def compute(
#         self,
#         symbol: str,
#         end_date: Optional[str] = None,
#         **kwargs,
#     ) -> pd.Series:
#         date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
#         df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
#         if df.empty:
#             return pd.Series(dtype=float)
# 
#         required_cols = {"close", "volume"}
#         if not required_cols.issubset(df.columns):
#             return pd.Series(dtype=float)
# 
#         df = df.sort_index()
#         returns = df["close"].pct_change(fill_method=None).dropna()
#         volumes = df["volume"].loc[returns.index]
# 
#         valid_mask = volumes > 0
#         if not valid_mask.any():
#             return pd.Series(dtype=float)
# 
#         impact = (returns.abs() / volumes)[valid_mask]
#         avg_impact = impact.mean()
# 
#         return pd.Series([avg_impact], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("amihud_illiquidity", aliases=["amihud_intraday", "日内非流动性"])
class AmihudIlliquidityFactor(FactorBase):
    """日内 Amihud 非流动性因子：经典 Amihud 指标的日内版本。"""

    name = "amihud_illiquidity"
    category = "intraday"
    description = "日内 |收益率| / 成交量的均值，衡量市场非流动性"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        required_cols = {"close", "volume"}
        if not required_cols.issubset(df.columns):
            return pd.Series(dtype=float)

        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        volumes = df["volume"].loc[returns.index]

        valid_mask = volumes > 0
        if not valid_mask.any():
            return pd.Series(dtype=float)

        amihud = (returns.abs() / volumes)[valid_mask]
        avg_amihud = amihud.mean()

        return pd.Series([avg_amihud], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("intraday_turnover", aliases=["intraday_to", "日内换手率"])
class IntradayTurnoverFactor(FactorBase):
    """日内换手率因子：衡量日内成交量相对于流通股本或平均成交量的比例。"""

    name = "intraday_turnover"
    category = "intraday"
    description = "日内总成交量 / 流通股本（若不可用则用总成交量 / 中位数成交量作为相对换手率）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        if "volume" not in df.columns:
            return pd.Series(dtype=float)

        total_volume = df["volume"].sum()
        median_volume = df["volume"].median()

        if median_volume == 0:
            return pd.Series(dtype=float)

        relative_turnover = total_volume / median_volume

        return pd.Series([relative_turnover], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("volume_skewness", aliases=["vol_skew", "成交量偏度"])
class VolumeSkewnessFactor(FactorBase):
    """成交量偏度因子：衡量日内成交量分布的不对称性。"""

    name = "volume_skewness"
    category = "intraday"
    description = "日内成交量序列的偏度 (Skewness)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        if "volume" not in df.columns:
            return pd.Series(dtype=float)

        df = df.sort_index()
        volumes = df["volume"]

        if len(volumes) < 3:
            return pd.Series(dtype=float)

        skew = volumes.skew()

        return pd.Series([skew], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("volume_kurtosis", aliases=["vol_kurt", "成交量峰度"])
class VolumeKurtosisFactor(FactorBase):
    """成交量峰度因子：衡量日内成交量分布的尾部厚度。"""

    name = "volume_kurtosis"
    category = "intraday"
    description = "日内成交量序列的峰度 (Kurtosis)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        if "volume" not in df.columns:
            return pd.Series(dtype=float)

        df = df.sort_index()
        volumes = df["volume"]

        if len(volumes) < 4:
            return pd.Series(dtype=float)

        kurt = volumes.kurt()

        return pd.Series([kurt], index=[pd.Timestamp(date_str)])
