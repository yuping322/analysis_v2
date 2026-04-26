"""
宏观敏感度因子
"""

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
        # 获取股票日收益率
        stock_df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=window+20)
        if stock_df.empty:
            return pd.Series(dtype=float)
        stock_ret = stock_df["close"].pct_change()

        # 获取 Shibor 全量数据（不传 end_date，避免 AKShare 截断）
        macro_df = self.data_source.get_macro_indicator("shibor")
        if macro_df.empty:
            return pd.Series(dtype=float)
        shibor_change = macro_df["shibor"].diff()

        # 根据股票日期范围过滤 Shibor 数据
        stock_start = stock_df.index.min()
        stock_end = stock_df.index.max()
        shibor_change = shibor_change[(shibor_change.index >= stock_start) & (shibor_change.index <= stock_end)]

        # 对齐数据
        df = pd.DataFrame({"stock": stock_ret, "macro": shibor_change}).dropna()
        if len(df) < window:
            return pd.Series(dtype=float)

        # 滚动回归计算 Beta：直接使用滚动窗口协方差/方差
        cov = df["stock"].rolling(window).cov(df["macro"])
        var = df["macro"].rolling(window).var()
        beta = cov / var

        if end_date:
            beta = beta[beta.index <= pd.Timestamp(end_date)]
            
        count = kwargs.get("count")
        if count:
            beta = beta.tail(count)
        return beta
