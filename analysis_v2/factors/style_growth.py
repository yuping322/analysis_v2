"""
成长因子模块

实现：
- np_parent_growth          归母净利润增长率 (YoY)
- revenue_growth            营业收入增长率 (YoY)
- earnings_growth           盈利增长率 (同归母净利润增长率)

数据通过 AbstractDataSource 抽象接口获取：
- get_financial(table="income", period="quarterly") → 利润表季度数据
"""

from __future__ import annotations

from typing import Optional
import pandas as pd

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide, calc_ttm


def _find_column(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    """在 DataFrame 中查找匹配的列名。"""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _calc_ttm_growth(series: pd.Series) -> pd.Series:
    """
    计算 TTM 同比增长率。
    1. 对累计值去累计得到单季值
    2. 滚动4期求和得到 TTM
    3. TTM / 4期前TTM - 1
    """
    if series.empty or len(series) < 2:
        return pd.Series(dtype=float)

    is_q1 = series.index.month == 3
    discrete = series.diff()
    discrete[is_q1] = series[is_q1]
    ttm = discrete.rolling(window=4, min_periods=4).sum()
    prev_ttm = ttm.shift(4)
    return safe_divide(ttm - prev_ttm, prev_ttm.abs())


@FactorRegistry.register(
    "np_parent_growth",
    aliases=["np_parent_company_owners_growth_rate", "净利润增长率"],
)
class NpParentGrowthFactor(FactorBase):
    name = "np_parent_growth"
    category = "growth"
    description = "归母净利润同比增长率 (YoY)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        np_col = _find_column(
            df,
            ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润", "净利润(归属母公司股东的净利润)"],
        )
        if np_col is None:
            np_col = _find_column(df, ["net_profit", "净利润"])
        if np_col is None:
            return pd.Series(dtype=float)

        net_profit = df[np_col].astype(float)
        growth = _calc_ttm_growth(net_profit)

        if end_date:
            growth = growth[growth.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            growth = growth.tail(count)

        return growth


@FactorRegistry.register(
    "revenue_growth",
    aliases=["营收增长率", "sales_growth"],
)
class RevenueGrowthFactor(FactorBase):
    name = "revenue_growth"
    category = "growth"
    description = "营业收入TTM同比增长率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        rev_col = _find_column(
            df,
            ["operating_revenue", "营业收入", "营业总收入"],
        )
        if rev_col is None:
            rev_col = _find_column(df, ["total_revenue"])
        if rev_col is None:
            return pd.Series(dtype=float)

        revenue = df[rev_col].astype(float)
        growth = _calc_ttm_growth(revenue)

        if end_date:
            growth = growth[growth.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            growth = growth.tail(count)

        return growth


@FactorRegistry.register(
    "earnings_growth",
    aliases=["earnings_growth", "盈利增长率"],
)
class EarningsGrowthFactor(FactorBase):
    name = "earnings_growth"
    category = "growth"
    description = "盈利增长率 (同归母净利润增长率)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        factor = FactorRegistry.get("np_parent_growth")
        if factor is None:
            return pd.Series(dtype=float)
        return factor.compute(symbol, end_date=end_date, **kwargs)


__all__ = [
    "NpParentGrowthFactor",
    "RevenueGrowthFactor",
    "EarningsGrowthFactor",
]
