"""
Expense
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..base import FactorBase, FactorRegistry
from ...core.fin_normalize import _normalize_balance, _normalize_income
from ...core.utils import safe_divide
from ._utils import _SerialComputeBatchMixin, _get_col, _get_revenue, _get_total_shares, _ttm, _calc_yoy_growth

logger = logging.getLogger(__name__)


class AdministrationExpenseTTMFactor(FactorBase):
    name = "administration_expense_ttm"
    category = "financial"
    description = "管理费用TTM = 最近4个季度管理费用之和"
    detail = (
        "数据来源：利润表 (income: admin_expense)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. TTM管理费用 = Q1管理费用 + Q2管理费用 + Q3管理费用 + Q4管理费用\n2. 通过calc_ttm去累计逻辑实现滚动12个月求和\n"
        "经济含义：滚动12个月管理费用总额，反映企业管理性支出规模\n"
        "符号处理/解读：正值表示费用支出；金额过高可能侵蚀利润\n"
        "缺失处理：管理费用字段不存在时返回空序列\n"
        "使用场景/局限：用于费用控制和期间费用率分析，需结合营收规模判断合理性"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty or "admin_expense" not in income.columns:
            return pd.Series(dtype=float)

        expense = income["admin_expense"].astype(float)
        result = _ttm(expense)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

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
        result = ctx.fin_ttm("admin_expense")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "asset_impairment_loss_ttm",
    aliases=["asset_impairment_loss_ttm", "资产减值损失TTM"],
)


class FinancialExpenseTTMFactor(FactorBase):
    name = "financial_expense_ttm"
    category = "financial"
    description = "财务费用TTM = 最近4个季度财务费用之和"
    detail = (
        "数据来源：利润表 (income: financial_expense)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. TTM财务费用 = Σ(最近4个季度财务费用)\n"
        "经济含义：滚动12个月财务费用总额，反映企业融资成本\n"
        "符号处理/解读：正值表示净融资成本支出；负值表示利息收入大于支出（如现金充裕企业）\n"
        "缺失处理：财务费用字段不存在时返回空序列\n"
        "使用场景/局限：用于分析企业融资成本和财务杠杆负担"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty or "financial_expense" not in income.columns:
            return pd.Series(dtype=float)

        expense = income["financial_expense"].astype(float)
        result = _ttm(expense)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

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
        result = ctx.fin_ttm("financial_expense")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("financial_liability", aliases=["金融负债"])


class SaleExpenseTTMFactor(FactorBase):
    name = "sale_expense_ttm"
    category = "financial"
    description = "销售费用TTM（过去4季度求和）"
    detail = (
        "数据来源：利润表 (income: sale_expense/销售费用)\n"
        "构造/计算方法：\n1. TTM销售费用 = Σ(最近4个季度销售费用)\n"
        "经济含义：滚动12个月销售费用总额，反映企业销售投入规模\n"
        "符号处理/解读：正值表示销售费用支出\n"
        "缺失处理：数据缺失时返回空序列\n"
        "使用场景/局限：用于费用分析和销售费用率计算"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        expense = _get_col(income, ["sale_expense", "销售费用"])
        if expense is None:
            return pd.Series(dtype=float)

        series = _ttm(expense)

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
        result = ctx.fin_ttm("sale_expense")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "development_expenditure",
    aliases=["development_expenditure", "研发支出"],
)


class DevelopmentExpenditureTTMFactor(FactorBase):
    name = "development_expenditure"
    category = "financial"
    description = "研发支出TTM = 最近4个季度研发支出之和"
    detail = (
        "数据来源：利润表 (income: research_expense/研发费用/rd_expense/开发支出)\n"
        "构造/计算方法：\n1. TTM研发支出 = Σ(最近4个季度研发支出)\n"
        "经济含义：滚动12个月研发支出总额，反映企业研发投入规模\n"
        "符号处理/解读：正值表示研发支出，值越高研发投入越大\n"
        "缺失处理：数据缺失时返回空序列\n"
        "使用场景/局限：用于费用分析和研发投入评估"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        expense = _get_col(
            income, ["research_expense", "研发费用", "rd_expense", "开发支出"]
        )
        if expense is None:
            return pd.Series(dtype=float)

        series = _ttm(expense)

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
        result = ctx.fin_ttm("research_expense")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================================
# 成长因子扩展
# ============================================================================


@FactorRegistry.register("surplus_reserve_fund_per_share", aliases=["每股盈余公积金"])


class AssetImpairmentLossTTMFactor(FactorBase):
    name = "asset_impairment_loss_ttm"
    category = "financial"
    description = "资产减值损失TTM = 最近4个季度资产减值损失之和"
    detail = (
        "数据来源：利润表 (income: asset_impairment_loss)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. |资产减值损失| = 资产减值损失取绝对值\n2. TTM资产减值损失 = Σ(最近4个季度|资产减值损失|)\n注：原始数据正负号不统一，统一取绝对值\n"
        "经济含义：滚动12个月资产减值损失总额，反映企业资产质量变化\n"
        "符号处理/解读：绝对值越大说明资产减值越多，资产质量可能恶化。原始数据正负号不统一，统一取绝对值\n"
        "缺失处理：资产减值损失字段不存在时返回空序列\n"
        "使用场景/局限：用于分析企业资产质量变化趋势，警惕巨额减值风险"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty or "asset_impairment_loss" not in income.columns:
            return pd.Series(dtype=float)

        loss = income["asset_impairment_loss"].astype(float)
        # 商业源 asset_impairment_loss 为正，我提供的数据为负
        # 取绝对值对齐
        loss = loss.abs()
        result = _ttm(loss)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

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
        loss = ctx.fin_ttm("asset_impairment_loss")
        result = np.abs(loss)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("capital_reserve_fund_per_share", aliases=["每股资本公积金"])


class NonOperatingNetProfitTTMFactor(FactorBase):
    name = "non_operating_net_profit_ttm"
    category = "financial"
    description = "营业外收支净额TTM（过去4季度求和）"
    detail = (
        "数据来源：利润表 (income: non_operating_net_profit/营业外收支净额，或 non_operating_income - non_operating_expense)\n"
        "构造/计算方法：\n1. 营业外收支净额 = 营业外收入 - 营业外支出\n2. TTM营业外收支净额 = Σ(最近4个季度营业外收支净额)\n3. 优先取净额字段，否则手动计算\n"
        "经济含义：滚动12个月营业外收支净额，反映非经常性项目对利润的影响\n"
        "符号处理/解读：正值表示营业外净收益，负值表示营业外净损失\n"
        "缺失处理：所有相关字段均缺失时返回空序列\n"
        "使用场景/局限：用于分析非经常性项目对利润的影响规模和持续性"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        non_op = _get_col(income, ["non_operating_net_profit", "营业外收支净额"])
        if non_op is None:
            non_op_income = _get_col(income, ["non_operating_income", "营业外收入"])
            non_op_expense = _get_col(income, ["non_operating_expense", "营业外支出"])
            if non_op_income is not None and non_op_expense is not None:
                non_op = non_op_income - non_op_expense
        if non_op is None:
            return pd.Series(dtype=float)

        series = _ttm(non_op)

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
        non_op = ctx.fin("non_operating_net_profit")
        non_op_income = ctx.fin("non_operating_income")
        non_op_expense = ctx.fin("non_operating_expense")
        non_op_calc = non_op_income - non_op_expense
        non_op_combined = np.where(np.isnan(non_op), non_op_calc, non_op)
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import (
            _decumulate_quarterly,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_sum as _rsum,
        )

        decum = _decumulate_quarterly(
            non_op_combined, gl, ng, ctx.report_months, np.nan
        )
        result = _rsum(decum, gl, 4, 4)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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


@FactorRegistry.register(
    "np_parent_company_owners_ttm", aliases=["归属于母公司股东的净利润TTM"]
)


class ValueChangeProfitTTMFactor(FactorBase):
    name = "value_change_profit_ttm"
    category = "financial"
    description = "价值变动净收益TTM（过去4季度求和）"
    detail = (
        "数据来源：利润表 (income: fair_value_change_income/公允价值变动收益/value_change_profit/价值变动净收益)\n"
        "构造/计算方法：\n1. TTM公允价值变动净收益 = Σ(最近4个季度公允价值变动净收益)\n"
        "经济含义：滚动12个月公允价值变动净收益，反映金融资产/负债估值变动对利润的影响\n"
        "符号处理/解读：正值表示公允价值上升带来收益，负值表示下跌带来损失\n"
        "缺失处理：数据缺失时返回空序列\n"
        "使用场景/局限：用于分析金融资产估值变动对利润的影响，非经常性项目"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        vcp = _get_col(
            income,
            [
                "fair_value_change_income",
                "FAIRVALUE_CHANGE_INCOME",
                "value_change_profit",
                "价值变动净收益",
                "公允价值变动收益",
            ],
        )
        if vcp is None:
            return pd.Series(dtype=float)

        series = _ttm(vcp)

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
        vcp = ctx.fin_ttm("fair_value_change_income")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.isnan(vcp),
                ctx.fin_ttm("value_change_profit"),
                vcp,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("altman_z", aliases=["ALTMAN_Z", "AltmanZ", "Z-Score"])


class OperatingCostTTMFactor(FactorBase):
    name = "operating_cost_ttm"
    category = "financial"
    description = "营业成本TTM（过去4季度求和）"
    detail = (
        "数据来源：利润表 (income: operating_cost/营业成本)\n"
        "构造/计算方法：\n1. TTM营业成本 = Σ(最近4个季度营业成本)\n"
        "经济含义：滚动12个月营业成本总额\n"
        "符号处理/解读：正值表示成本支出规模\n"
        "缺失处理：数据缺失时返回空序列\n"
        "使用场景/局限：用于成本分析和毛利率计算"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        cost = _get_col(income, ["operating_cost", "营业成本"])
        if cost is None:
            return pd.Series(dtype=float)

        series = _ttm(cost)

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
        result = ctx.fin_ttm("operating_cost")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "operating_cycle",
    aliases=["营业周期"],
)


class TotalOperatingRevenueTTMFactor(FactorBase):
    name = "total_operating_revenue_ttm"
    category = "financial"
    description = "营业总收入TTM（过去4季度求和）"
    detail = (
        "数据来源：利润表 (income: total_revenue/营业总收入，回退到 operating_revenue/营业收入)\n"
        "构造/计算方法：\n1. TTM营业总收入 = Σ(最近4个季度营业总收入)\n2. 通过calc_ttm去累计逻辑实现\n"
        "经济含义：滚动12个月营业总收入总额\n"
        "符号处理/解读：正值表示总营收规模\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景/局限：核心营收指标，用于计算总营收增长率"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income, ["total_revenue", "营业总收入"])
        if revenue is None:
            revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            return pd.Series(dtype=float)

        series = _ttm(revenue)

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
        total_revenue_ttm = ctx.fin_ttm("total_revenue")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.isnan(total_revenue_ttm),
                ctx.fin_ttm("operating_revenue"),
                total_revenue_ttm,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("total_profit_growth_rate", aliases=["利润总额增长率"])


class TotalProfitTTMFactor(FactorBase):
    name = "total_profit_ttm"
    category = "financial"
    description = "利润总额TTM（过去4季度求和）"
    detail = (
        "数据来源：利润表 (income: total_profit/利润总额)\n"
        "构造/计算方法：\n1. TTM利润总额 = Σ(最近4个季度利润总额)\n"
        "经济含义：滚动12个月利润总额（税前利润）\n"
        "符号处理/解读：正值表示税前盈利\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景/局限：用于分析税前利润水平和计算有效税率"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        total_profit = _get_col(income, ["total_profit", "利润总额"])
        if total_profit is None:
            return pd.Series(dtype=float)

        series = _ttm(total_profit)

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
        result = ctx.fin_ttm("total_profit")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("value_change_profit_ttm", aliases=["价值变动净收益TTM"])


class OperatingRevenueTTMFactor(FactorBase):
    name = "operating_revenue_ttm"
    category = "financial"
    description = "营业收入TTM = 最近4个季度营业收入之和"
    detail = (
        "数据来源：利润表 (income: operating_revenue/total_revenue)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. TTM营业收入 = Σ(最近4个季度营业收入)\n2. 优先取operating_revenue，回退到total_revenue\n"
        "经济含义：滚动12个月营业收入总额\n"
        "符号处理/解读：正值表示营收规模\n"
        "缺失处理：营收字段不存在时返回空序列\n"
        "使用场景/局限：核心营收指标，用于计算营收增长率和各类比率"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        if "operating_revenue" in income.columns:
            revenue = income["operating_revenue"].astype(float)
        elif "total_revenue" in income.columns:
            revenue = income["total_revenue"].astype(float)
        else:
            return pd.Series(dtype=float)

        result = _ttm(revenue)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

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
        revenue = ctx.fin_ttm("operating_revenue")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.isnan(revenue), ctx.fin_ttm("total_revenue"), revenue)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("retained_earnings", aliases=["留存收益"])


class NpParentCompanyOwnersTTMFactor(FactorBase):
    name = "np_parent_company_owners_ttm"
    category = "financial"
    description = "归属于母公司股东的净利润TTM（过去4季度求和）"
    detail = (
        "数据来源：利润表 (income: net_profit_parent/归属于母公司股东的净利润/归母净利润，回退到 net_profit/净利润)\n"
        "构造/计算方法：\n1. TTM归母净利润 = Σ(最近4个季度归母净利润)\n2. 通过calc_ttm去累计逻辑实现\n"
        "经济含义：滚动12个月归属于母公司股东的净利润\n"
        "符号处理/解读：正值表示归母净利润盈利\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景/局限：核心盈利指标，用于计算归母EPS和PEG等衍生因子"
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
        if np_parent is None:
            return pd.Series(dtype=float)

        series = _ttm(np_parent)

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
        result = ctx.fin_ttm("net_profit_parent")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "ocf_to_op_profit", aliases=["ocf_to_operating_profit", "经营现金流/营业利润"]
)


class OCFTOOpProfitFactor(_SerialComputeBatchMixin, FactorBase):
    name = "ocf_to_op_profit"
    category = "financial"
    description = "经营现金流/营业利润"
    detail = (
        "数据来源：利润表 (income: operating_profit)、现金流量表 (cashflow: operating_cash_flow)\n"
        "构造/计算方法：\n1. 经营现金流/营业利润 = 经营活动现金流 / 营业利润\n2. 当营业利润缺失时回退到净利润\n"
        "经济含义：经营现金流对营业利润的覆盖倍数，衡量利润的现金保障程度\n"
        "符号处理/解读：值>1表示利润有足额现金支撑，利润质量高；<1表示利润含金量差\n"
        "缺失处理：营业利润/净利润缺失时返回空序列；经营现金流不可用时返回NaN\n"
        "使用场景/局限：用于评估利润质量，甄别有利润无现金的情况"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)
        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            op_profit = _get_col(income, ["net_profit", "净利润"])
        if op_profit is None:
            return pd.Series(dtype=float)

        ocf = None
        try:
            cashflow_raw = self.data_source.get_financial(
                symbol, table="cashflow", period="quarterly"
            )
            if not cashflow_raw.empty:
                ocf = _get_col(
                    cashflow_raw,
                    [
                        "经营活动产生的现金流量净额",
                        "net_operate_cash_flow",
                        "经营活动现金流量净额",
                        "operating_cash_flow",
                    ],
                )
        except Exception as e:
            logger.warning(f"cashflow fetch failed: {e}")

        if ocf is None:
            ocf = pd.Series(np.nan, index=op_profit.index)

        op_profit = op_profit.astype(float)
        ocf = ocf.astype(float).reindex(op_profit.index, method="ffill")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(op_profit) > 1e-12, ocf / op_profit, np.nan)
        series = pd.Series(result, index=op_profit.index, dtype=float)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series
