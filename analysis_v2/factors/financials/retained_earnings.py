"""
Retained Earnings
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..base import FactorBase, FactorRegistry
from ..core.fin_normalize import _normalize_balance, _normalize_income
from ..core.utils import safe_divide
from ._utils import _SerialComputeBatchMixin, _get_col, _get_revenue, _get_total_shares, _ttm, _calc_yoy_growth

logger = logging.getLogger(__name__)


class RetainedEarningsFactor(FactorBase):
    name = "retained_earnings"
    category = "financial"
    description = "留存收益 = 盈余公积金 + 未分配利润"
    detail = (
        "数据来源：资产负债表 (balance: surplus_reserve/surplus_reserve_fund/盈余公积金, undistributed_profit/UNASSIGN_RPOFIT/未分配利润)\n"
        "构造/计算方法：\n1. 留存收益 = 盈余公积金 + 未分配利润\n"
        "经济含义：企业历年累计留存收益总额（来自利润的累积）\n"
        "符号处理/解读：正值表示累计盈利留存，是分红的基础\n"
        "缺失处理：两个字段均缺失时返回空序列；单个字段缺失时另一个单独纳入\n"
        "使用场景/局限：用于评估企业内生积累和分红潜力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        surplus_reserve = _get_col(
            balance, ["surplus_reserve", "surplus_reserve_fund", "盈余公积金"]
        )
        undistributed_profit = _get_col(
            balance, ["undistributed_profit", "UNASSIGN_RPOFIT", "未分配利润"]
        )

        if surplus_reserve is None and undistributed_profit is None:
            return pd.Series(dtype=float)

        components = []
        if surplus_reserve is not None:
            components.append(surplus_reserve)
        if undistributed_profit is not None:
            components.append(undistributed_profit)

        series = pd.concat(components, axis=1).sum(axis=1)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        surplus_reserve = ctx.fin("surplus_reserve")
        undistributed_profit = ctx.fin("undistributed_profit")
        result = np.nansum([surplus_reserve, undistributed_profit], axis=0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("retained_earnings_per_share", aliases=["每股留存收益"])


