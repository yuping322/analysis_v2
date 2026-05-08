"""
宏观敏感度因子
"""
from __future__ import annotations


from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry


@FactorRegistry.register("shibor_beta", aliases=["shibor_beta", "利率敏感度"])
class ShiborBetaFactor(FactorBase):
    """利率敏感度因子：个股收益率对 Shibor 隔夜利率变化的敏感度。"""

    name = "shibor_beta"
    category = "macro"
    description = "股票收益率对 Shibor 隔夜利率变化的 60 日回归系数"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        window: int = 60,
        **kwargs,
    ) -> pd.Series:
        stock_df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=window+20)
        if stock_df.empty:
            return pd.Series(dtype=float)
        stock_ret = stock_df["close"].pct_change(fill_method=None)

        macro_df = self.data_source.get_macro_indicator("shibor")
        if macro_df.empty:
            return pd.Series(dtype=float)
        shibor_change = macro_df["shibor"].diff()

        stock_ret.index = pd.to_datetime(stock_ret.index.date)
        stock_start = stock_ret.index.min()
        stock_end = stock_ret.index.max()
        shibor_change = shibor_change[(shibor_change.index >= stock_start) & (shibor_change.index <= stock_end)]

        df = pd.DataFrame({"stock": stock_ret, "macro": shibor_change}).dropna()
        if len(df) < window:
            return pd.Series(dtype=float)

        cov = df["stock"].rolling(window).cov(df["macro"])
        var = df["macro"].rolling(window).var()
        beta = cov / var

        if end_date:
            beta = beta[beta.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count:
            beta = beta.tail(count)
        return beta
