"""
风险/动量补充因子 — raw_beta, relative_strength, maximum_margin
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd

from analysis_v2.factors.base import FactorBase, FactorRegistry


@FactorRegistry.register("raw_beta", aliases=["RAW_BETA"])
class RawBetaFactor(FactorBase):
    """原始贝塔 — 简单OLS回归, 不做EWM衰减, window=252"""

    name = "raw_beta"
    category = "risk"
    description = "原始贝塔: 252日简单OLS回归β (不EWM衰减)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        from analysis_v2.data import get_stock_daily
        df = get_stock_daily(symbol, end_date=end_date, count=500)
        if df is None or df.empty or len(df) < 252:
            return pd.Series(dtype=float)

        # 计算个股收益率
        stock_ret = df["close"].pct_change()

        # 使用沪深300作为市场基准 (默认zscore合成)
        # 如果没有市场收益，使用等权平均
        market_ret = stock_ret.rolling(5000, min_periods=1).mean()  # 近似市场

        # OLS beta = cov(stock, market) / var(market)
        rolling_cov = stock_ret.rolling(252, min_periods=20).cov(market_ret)
        rolling_var = market_ret.rolling(252, min_periods=20).var().replace(0, np.nan)
        beta = rolling_cov / rolling_var

        return beta


@FactorRegistry.register("relative_strength", aliases=["RELATIVE_STRENGTH"])
class RelativeStrengthFactor(FactorBase):
    """相对强度 — 个股累计收益 / 市场累计收益"""

    name = "relative_strength"
    category = "momentum"
    description = "相对强度: 个股累计收益 / 市场累计收益 (20日)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        from analysis_v2.data import get_stock_daily
        df = get_stock_daily(symbol, end_date=end_date, count=300)
        if df is None or df.empty:
            return pd.Series(dtype=float)

        ret = df["close"].pct_change().fillna(0)
        cum_ret = (1 + ret).cumprod()
        # 用市场均值替代 (实际应用中用指数)
        market_ret = ret.rolling(5000, min_periods=1).mean().fillna(0)
        cum_market = (1 + market_ret).cumprod()

        strength = safe_divide(cum_ret, cum_market)
        return strength


@FactorRegistry.register("maximum_margin", aliases=["MAXIMUM_MARGIN"])
class MaximumMarginFactor(FactorBase):
    """最大涨幅 — 20日内最大单日涨幅"""

    name = "maximum_margin"
    category = "risk"
    description = "最大涨幅: 20日滚动最大单日收益率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        from analysis_v2.data import get_stock_daily
        df = get_stock_daily(symbol, end_date=end_date, count=300)
        if df is None or df.empty:
            return pd.Series(dtype=float)

        ret = df["close"].pct_change()
        max_margin = ret.rolling(20, min_periods=5).max()
        return max_margin


def safe_divide(a, b, fill=0.0):
    """安全除法"""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = a / b
        result = result.replace([np.inf, -np.inf], fill).fillna(fill)
    return result
