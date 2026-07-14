"""
基础财务因子子模块
"""
from __future__ import annotations

import logging
from typing import ClassVar

import numpy as np
import pandas as pd

from ...core.fin_cache import (
    _col_cache,
    _df_key,
    _norm_balance_cache,
    _norm_cashflow_cache,
    _norm_income_cache,
    _ttm_cache,
)
from ...core.utils import calc_ttm, safe_divide
from ...data._error import API_EXCEPTIONS
from ..base import FactorBase, FactorComputeError, FactorRegistry
from ...core.fin_normalize import (
    _NS,
    _normalize_balance,
    _normalize_cashflow,
    _normalize_income,
)

from ._utils import (
    _ttm,
    _get_col,
    _get_revenue,
    _get_total_shares,
    _calc_yoy_growth,
    _SerialComputeBatchMixin,
)

logger = logging.getLogger(__name__)

@FactorRegistry.register("non_recurring_gain_loss", aliases=["非经常性损益"])
class NonRecurringGainLossFactor(FactorBase):
    name = "non_recurring_gain_loss"
    category = "financial"
    description = "非经常性损益 = 归母净利润 - 扣非净利润"
    detail = (
        "数据来源：利润表 (income: net_profit_parent, adjusted_net_profit)\n"
        "构造/计算方法：\n1. 非经常性损益 = 归母净利润 - 扣非净利润\n"
        "经济含义：非经常性损益金额，即归母净利润中非核心业务产生的部分\n"
        "符号处理/解读：正值表示非经常性收益增加了利润，负值表示非经常性损失减少了利润\n"
        "缺失处理：归母净利润或扣非净利润缺失时返回空序列\n"
        "使用场景/局限：用于分析利润质量，非经常性损益过高说明利润质量差"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        np_parent = _get_col(
            income, ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润"]
        )
        if np_parent is None:
            np_parent = _get_col(income, ["net_profit", "净利润"])

        deducted = _get_col(
            income,
            [
                "adjusted_net_profit",
                "扣除非经常性损益后的净利润",
                "扣非净利润",
            ],
        )

        if np_parent is None or deducted is None:
            return pd.Series(dtype=float)

        common_idx = np_parent.index.intersection(deducted.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = np_parent.loc[common_idx] - deducted.loc[common_idx]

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
        np_parent = ctx.fin("net_profit_parent")
        deducted = ctx.fin("adjusted_net_profit")
        result = np_parent - deducted
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
