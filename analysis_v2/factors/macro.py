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
    detail = (
        "数据来源：get_stock_daily（个股日线close），get_macro_indicator（shibor隔夜利率）\n"
        "构造/计算方法：\n1. 个股日收益率：r_stock = Closeₜ / Closeₜ₋₁ - 1\n"
        "2. Shibor变化：ΔShibor = Shiborₜ - Shiborₜ₋₁\n"
        "3. Beta = Cov(r_stock, ΔShibor) / Var(ΔShibor)，60日滚动窗口\n"
        "或使用OLS回归：Beta = Σ(r - r̄)(ΔShibor - mean(ΔShibor)) / Σ(ΔShibor - mean(ΔShibor))²\n"
        "注：Beta表示对货币市场利率变化的敏感度\n"
        "经济含义：度量个股对货币市场利率变化的敏感程度，反映利率风险敞口\n"
        "符号处理/解读：负值表示利率上升时股价下跌（大多数股票），正值表示利率上升时股价反而上涨\n"
        "缺失处理：数据不足60日或Shibor数据缺失时返回空Series\n"
        "使用场景/局限：用于宏观风险暴露分析，了解持仓组合的利率敏感性；Shibor隔夜利率变动较小可能导致beta不稳定"
    )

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
