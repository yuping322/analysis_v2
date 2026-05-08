"""
事件驱动与股东行为因子
"""
from __future__ import annotations


from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry


@FactorRegistry.register("shareholder_count_change", aliases=["shareholder_count_change", "股东人数变化"])
class ShareholderCountChangeFactor(FactorBase):
    """股东人数变化因子：人数减少通常被视为筹码趋于集中，利好价格。"""

    name = "shareholder_count_change"
    category = "events"
    description = "股东人数较上期变化比例（取负值，正值代表人数减少）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        df = self.data_source.get_shareholder_data(symbol, end_date=end_date)
        if df.empty or "num_shareholders_change" not in df.columns:
            return pd.Series(dtype=float)

        # 取负值：人数减少（筹码集中）为正向因子
        result = -df["num_shareholders_change"] / 100.0

        count = kwargs.get("count")
        if count:
            result = result.tail(count)
        return result


@FactorRegistry.register("dividend_yield_trailing", aliases=["dividend_yield_trailing", "股息率"])
class DividendYieldTrailingFactor(FactorBase):
    """滚动股息率因子：过去12个月分红额 / 当前市值。"""

    name = "dividend_yield_trailing"
    category = "events"
    description = "过去12个月累计现金分红 / 当前市值"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        # 获取分红数据
        div_df = self.data_source.get_dividend(symbol)
        if div_df.empty or "cash_dividend" not in div_df.columns:
            return pd.Series(dtype=float)

        # 获取市值数据
        val_df = self.data_source.get_valuation(symbol, end_date=end_date)
        if val_df.empty or "market_cap" not in val_df.columns:
            return pd.Series(dtype=float)

        # 计算滚动分红额
        cash_div = div_df["cash_dividend"]
        # Forward-fill the dividend series to handle sparse data, then compute rolling
        cash_div_daily = cash_div.reindex(pd.date_range(cash_div.index.min(), cash_div.index.max(), freq='B')).fillna(0)
        trailing_div = cash_div_daily.rolling(window="365D").sum()

        # 对齐市值日期
        common_idx = trailing_div.index.intersection(val_df.index)
        if len(common_idx) == 0:
            # 如果没有重合日期，尝试向前填充
            trailing_div = trailing_div.reindex(val_df.index, method="ffill")
        else:
            trailing_div = trailing_div.reindex(val_df.index, method="ffill")

        market_cap = val_df["market_cap"]
        dy = trailing_div / market_cap

        if end_date:
            dy = dy[dy.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count:
            dy = dy.tail(count)
        return dy
