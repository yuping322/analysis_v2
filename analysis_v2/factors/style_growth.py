"""
成长因子模块

实现：
- np_parent_growth          归母净利润增长率 (YoY)
- revenue_growth            营业收入增长率 (YoY)
- earnings_growth           盈利增长率 (同归母净利润增长率)

数据通过 AbstractDataSource 抽象接口获取：
- get_financial(table="income", period="quarterly") → 利润表季度数据
"""

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide


def _find_column(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    """在 DataFrame 中查找匹配的列名。"""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _calc_yoy_growth(series: pd.Series) -> pd.Series:
    """
    计算同比增长率，基于日期索引的年份对齐而非简单 shift(4)。
    如果某季度缺失，shift(4) 会导致错位比较（如 Q3 对比去年 Q2）。
    此函数通过提取年份和季度信息，确保严格对比同一季度。
    """
    if series.empty or len(series) < 2:
        return pd.Series(dtype=float)

    df = series.to_frame(name="value")
    df["year"] = df.index.year
    df["quarter"] = df.index.quarter

    result = pd.Series(dtype=float, index=series.index)

    for idx in df.index:
        current_year = df.loc[idx, "year"]
        current_quarter = df.loc[idx, "quarter"]

        same_quarter_prev_year = df[
            (df["year"] == current_year - 1) & (df["quarter"] == current_quarter)
        ]

        if len(same_quarter_prev_year) == 0:
            result.loc[idx] = np.nan
            continue

        prev_value = same_quarter_prev_year["value"].iloc[-1]
        curr_value = df.loc[idx, "value"]
        result.loc[idx] = safe_divide(curr_value - prev_value, np.abs(prev_value))

    return result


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
            ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润"],
        )
        if np_col is None:
            np_col = _find_column(df, ["net_profit"])
        if np_col is None:
            return pd.Series(dtype=float)

        net_profit = df[np_col].astype(float)
        growth = _calc_yoy_growth(net_profit)

        if end_date:
            growth = growth[growth.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            growth = growth.tail(count)

        return growth


@FactorRegistry.register(
    "revenue_growth",
    aliases=["operating_revenue_growth_rate", "revenue_growth", "营收增长率"],
)
class RevenueGrowthFactor(FactorBase):
    name = "revenue_growth"
    category = "growth"
    description = "营业收入同比增长率 (YoY)"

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
        growth = _calc_yoy_growth(revenue)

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
