"""
风险/动量补充因子 — raw_beta, relative_strength, maximum_margin
"""
from __future__ import annotations
from typing import Optional, List
import numpy as np
import pandas as pd

from analysis_v2.factors.base import FactorBase, FactorRegistry


def _get_market_returns(data_source, market_index_symbol, end_date, count=500):
    """获取市场基准收益率序列

    优先使用市场指数，fallback 到 None。
    """
    try:
        idx = data_source.get_index_daily(
            market_index_symbol, end_date=end_date, count=count
        )
        if idx is not None and not idx.empty:
            close_col = "close" if "close" in idx.columns else idx.columns[0]
            return idx[close_col].pct_change()
    except Exception:
        pass
    return None


@FactorRegistry.register("raw_beta", aliases=["RAW_BETA"])
class RawBetaFactor(FactorBase):
    """原始贝塔 — 简单OLS回归, 不做EWM衰减, window=252"""

    name = "raw_beta"
    category = "risk"
    description = "原始贝塔: 252日简单OLS回归β (不EWM衰减)"
    market_index_symbol = "000300.SH"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=500)
        if df is None or df.empty or len(df) < 252:
            return pd.Series(dtype=float)

        stock_ret = df["close"].pct_change()
        market_ret = _get_market_returns(
            self.data_source, self.market_index_symbol, end_date, count=500
        )
        if market_ret is None:
            return pd.Series(dtype=float)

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
    market_index_symbol = "000300.SH"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=300)
        if df is None or df.empty:
            return pd.Series(dtype=float)

        ret = df["close"].pct_change().fillna(0)
        cum_ret = (1 + ret).cumprod()
        market_ret = _get_market_returns(
            self.data_source, self.market_index_symbol, end_date, count=300
        )
        if market_ret is None:
            market_ret = pd.Series(0, index=ret.index)
        cum_market = (1 + market_ret.fillna(0)).cumprod()

        strength = safe_divide(cum_ret, cum_market)
        return strength


@FactorRegistry.register("maximum_margin", aliases=["MAXIMUM_MARGIN"])
class MaximumMarginFactor(FactorBase):
    """最大涨幅 — 20日内最大单日涨幅"""

    name = "maximum_margin"
    category = "risk"
    description = "最大涨幅: 20日滚动最大单日收益率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=300)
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
