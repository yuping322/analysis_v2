"""
日内波动率相关因子
包括已实现方差、双幂变差、跳跃指标、跳跃占比、分位数波动率和间歇性指标。
"""
from __future__ import annotations


from typing import Optional

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric


@FactorRegistry.register("realized_variance", aliases=["realized_var", "已实现方差"])
class RealizedVarianceFactor(FactorBase):
    """已实现方差因子：5分钟收益率平方和。"""

    name = "realized_variance"
    category = "intraday"
    description = "基于日内5分钟收益率平方和计算的已实现方差 (Realized Variance)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 2:
            return pd.Series(dtype=float)

        rv = float(np.sum(returns**2))
        return pd.Series([rv], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("bipower_variation", aliases=["bv", "双幂变差"])
class BiPowerVariationFactor(FactorBase):
    """双幂变差因子：对跳跃鲁棒的波动率估计。

    BV = sqrt(pi/2) * sum(|r_t| * |r_{t-1}|)
    """

    name = "bipower_variation"
    category = "intraday"
    description = "双幂变差 (Bi-Power Variation)，对价格跳跃鲁棒的波动率度量"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 3:
            return pd.Series(dtype=float)

        abs_returns = returns.abs()
        bv = float(np.sqrt(np.pi / 2) * np.sum(abs_returns.iloc[1:].values * abs_returns.iloc[:-1].values))
        return pd.Series([bv], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("jump_indicator", aliases=["jump_test", "跳跃指示器"])
class JumpIndicatorFactor(FactorBase):
    """跳跃指标因子：RV - BV，衡量日内价格跳跃的幅度。

    Jump = max(RV - BV, 0)
    """

    name = "jump_indicator"
    category = "intraday"
    description = "跳跃指标 (Jump Indicator)，等于 max(RV - BV, 0)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 3:
            return pd.Series(dtype=float)

        rv = float(np.sum(returns**2))

        abs_returns = returns.abs()
        bv = float(np.sqrt(np.pi / 2) * np.sum(abs_returns.iloc[1:].values * abs_returns.iloc[:-1].values))

        jump = max(rv - bv, 0.0)
        return pd.Series([jump], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("jump_ratio", aliases=["jump_ratio_intraday", "跳跃占比"])
class JumpRatioFactor(FactorBase):
    """跳跃占比因子：跳跃部分占总波动率的比例。

    Jump Ratio = Jump / RV = max(RV - BV, 0) / RV
    """

    name = "jump_ratio"
    category = "intraday"
    description = "跳跃占比 (Jump Ratio)，日内波动率中由跳跃贡献的比例"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 3:
            return pd.Series(dtype=float)

        rv = float(np.sum(returns**2))
        if abs(rv) < 1e-12:
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        abs_returns = returns.abs()
        bv = float(np.sqrt(np.pi / 2) * np.sum(abs_returns.iloc[1:].values * abs_returns.iloc[:-1].values))

        jump = max(rv - bv, 0.0)
        jump_ratio = jump / rv
        return pd.Series([jump_ratio], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("quantile_volatility", aliases=["q_vol", "分位数波动率"])
class QuantileVolatilityFactor(FactorBase):
    """分位数波动率因子：95分位与5分位收益率之差。

    QVol = Q(0.95) - Q(0.05)
    """

    name = "quantile_volatility"
    category = "intraday"
    description = "分位数波动率 (Quantile Volatility)，95%与5%分位数收益率之差"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 10:
            return pd.Series(dtype=float)

        q95 = float(np.percentile(returns, 95))
        q05 = float(np.percentile(returns, 5))
        q_vol = q95 - q05
        return pd.Series([q_vol], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("intermittency", aliases=["intermittency_index", "间歇性"])
class IntermittencyFactor(FactorBase):
    """间歇性因子：衡量波动率聚集程度。

    Intermittency = (sum(r^2))^2 / sum(r^4)
    值越大表示波动率越集中在少数时段（间歇性越强）。
    """

    name = "intermittency"
    category = "intraday"
    description = "间歇性指标 (Intermittency Index)，衡量波动率聚集程度"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 2:
            return pd.Series(dtype=float)

        r2_sum = float(np.sum(returns**2))
        r4_sum = float(np.sum(returns**4))

        if r4_sum < 1e-10:
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        intermittency = (r2_sum**2) / r4_sum
        return pd.Series([intermittency], index=[pd.Timestamp(date_str)])
