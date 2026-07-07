"""
Profitability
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


class OperateNetIncomeFactor(_SerialComputeBatchMixin, FactorBase):
    name = "OperateNetIncome"
    category = "financial"
    description = "经营活动净收益"
    detail = (
        "数据来源：利润表 (income)，字段 operate_net_income / 经营活动净收益\n"
        "构造/计算方法：\n1. 经营活动净收益 = 利润表直接取值（单季值）\n2. 该指标为直接引用字段，非计算得出\n"
        "经济含义：反映企业主营业务经营活动产生的净收益，区别于包含非经常性项目的净利润\n"
        "符号处理/解读：正值表示经营活动盈利，负值表示经营活动亏损\n"
        "缺失处理：字段不存在时返回空序列\n"
        "使用场景/局限：用于分析核心业务盈利能力，需结合扣非净利润综合判断"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        oni = _get_col(income, ["operate_net_income", "经营活动净收益"])
        if oni is None:
            return pd.Series(dtype=float)

        series = oni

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
        result = ctx.fin("operate_net_income")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("PEG", aliases=["市盈率相对盈利增长比率"])


class EBITFactor(FactorBase):
    name = "ebit"
    category = "financial"
    description = "息税前利润 = 净利润 + 所得税费用 + 利息支出"
    detail = (
        "数据来源：利润表 (income: net_profit, income_tax_expense, interest_expense)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. EBIT = 净利润 + 所得税费用 + 利息支出\n2. 当所得税或利息支出缺失时，默认取0\n"
        "经济含义：息税前利润，衡量企业不考虑资本结构和税负的盈利能力\n"
        "符号处理/解读：正值表示经营盈利足以覆盖利息和税负；负值表示经营亏损\n"
        "缺失处理：净利润缺失时返回空序列；利息支出和所得税费用默认为0\n"
        "使用场景/局限：用于比较不同资本结构企业的盈利能力，是计算利息覆盖倍数的基础"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        if "net_profit" not in income.columns:
            return pd.Series(dtype=float)

        net_profit = income["net_profit"].astype(float)

        tax = (
            income["income_tax_expense"].astype(float)
            if "income_tax_expense" in income.columns
            else 0
        )
        interest = (
            income["interest_expense"].astype(float)
            if "interest_expense" in income.columns
            else 0
        )

        result = net_profit + tax + interest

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
        net_profit = ctx.fin("net_profit")
        tax = ctx.fin("income_tax_expense")
        interest = ctx.fin("interest_expense")
        result = (
            net_profit + np.nan_to_num(tax, nan=0.0) + np.nan_to_num(interest, nan=0.0)
        )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "ebitda",
    aliases=["ebitda", "EBITDA", "息税折旧摊销前利润"],
)


class EBITDAFactor(FactorBase):
    name = "ebitda"
    category = "financial"
    description = "息税折旧摊销前利润 = 息税前利润(EBIT) + 折旧 + 摊销"
    detail = (
        "数据来源：利润表 (income: net_profit, income_tax_expense, interest_expense, depreciation, amortization)\n"
        "构造/计算方法：\n1. EBIT = 净利润 + 所得税费用 + 利息支出\n2. EBITDA = EBIT + 折旧 + 摊销\n3. 折旧/摊销缺失时取0\n"
        "经济含义：息税折旧摊销前利润，近似于经营活动产生的现金流\n"
        "符号处理/解读：正值表示企业产生正向经营现金流潜力\n"
        "缺失处理：净利润缺失时返回空序列；折旧/摊销数据可能不完整，缺失时默认为0\n"
        "使用场景/局限：广泛用于企业估值（EV/EBITDA），适用于资本密集型行业"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        if "net_profit" not in income.columns:
            return pd.Series(dtype=float)

        net_profit = income["net_profit"].astype(float)
        tax = (
            income["income_tax_expense"].astype(float)
            if "income_tax_expense" in income.columns
            else 0
        )
        interest = (
            income["interest_expense"].astype(float)
            if "interest_expense" in income.columns
            else 0
        )

        ebit = net_profit + tax + interest

        depreciation = 0
        if "depreciation" in income.columns:
            depreciation = income["depreciation"].astype(float)
        elif "fixed_assets_depreciation" in income.columns:
            depreciation = income["fixed_assets_depreciation"].astype(float)

        amortization = 0
        if "amortization" in income.columns:
            amortization = income["amortization"].astype(float)
        elif "long_term_deferred_expense" in income.columns:
            amortization = income["long_term_deferred_expense"].astype(float)

        result = ebit + depreciation + amortization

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
        net_profit = ctx.fin("net_profit")
        tax = ctx.fin("income_tax_expense")
        interest = ctx.fin("interest_expense")
        ebit = (
            net_profit + np.nan_to_num(tax, nan=0.0) + np.nan_to_num(interest, nan=0.0)
        )
        depreciation = ctx.fin("depreciation")
        if np.all(np.isnan(depreciation)):
            depreciation = ctx.fin("fixed_assets_depreciation")
        amortization = ctx.fin("amortization")
        if np.all(np.isnan(amortization)):
            amortization = ctx.fin("long_term_deferred_expense")
        result = (
            ebit
            + np.nan_to_num(depreciation, nan=0.0)
            + np.nan_to_num(amortization, nan=0.0)
        )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("eps", aliases=["EPS", "每股收益"])


class GrossIncomeRatioFactor(FactorBase):
    name = "gross_income_ratio"
    category = "financial"
    description = "销售毛利率 = (营业收入 - 营业成本) / 营业收入"
    detail = (
        "数据来源：利润表 (income: operating_revenue/total_revenue, operating_cost)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. 毛利 = 营业收入 - 营业成本\n2. 毛利率 = (营业收入 - 营业成本) / 营业收入\n3. 单季计算，非TTM\n"
        "经济含义：销售毛利率，衡量企业产品/服务的初始盈利能力\n"
        "符号处理/解读：值在0-1之间，越高越好；负值表示成本倒挂\n"
        "缺失处理：营收或成本数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业定价能力和成本控制，行业间差异较大"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None or "operating_cost" not in income.columns:
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)

        result = safe_divide(revenue - cost, revenue)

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
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        cost = ctx.fin("operating_cost")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(revenue) > 1e-12, (revenue - cost) / revenue, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "gross_profit_margin_pct", aliases=["gross_profit_margin_pct", "毛利率%"]
)


class GrossProfitMarginPctFactor(FactorBase):
    name = "gross_profit_margin_pct"
    category = "financial"
    description = "销售毛利率%（(营业收入 - 营业成本) / 营业收入 * 100）"
    detail = (
        "数据来源：财务指标表 (gross_profit_margin)，回退到利润表手动计算\n"
        "构造/计算方法：\n1. 毛利率 = (营业收入 - 营业成本) / 营业收入\n2. 毛利率% = 毛利率 × 100\n3. 优先取财务指标表gross_profit_margin字段，回退手动计算\n"
        "经济含义：毛利率的百分比表示\n"
        "符号处理/解读：值越高产品盈利能力越强；负值表示成本倒挂\n"
        "缺失处理：优先取财务指标，不可用时回退利润表计算\n"
        "使用场景/局限：毛利率分析是盈利能力分析的核心"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "gross_profit_margin" in indicators.columns:
            series = (
                pd.to_numeric(indicators["gross_profit_margin"], errors="coerce") * 100
            )
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            revenue = _get_col(income, ["total_revenue", "营业总收入"])
        cost = _get_col(income, ["operating_cost", "营业成本"])

        if revenue is None or cost is None:
            return pd.Series(dtype=float)

        series = safe_divide(revenue - cost, revenue) * 100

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
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        cost = ctx.fin("operating_cost")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(revenue) > 1e-12, (revenue - cost) / revenue * 100, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("gross_profit_ttm", aliases=["毛利TTM"])


class GrossProfitTTMFactor(FactorBase):
    name = "gross_profit_ttm"
    category = "financial"
    description = "毛利TTM = (营业收入 - 营业成本) 过去4季度求和"
    detail = (
        "数据来源：利润表 (income: total_revenue/operating_revenue, operating_cost)\n"
        "构造/计算方法：\n1. 单季毛利 = 营业收入 - 营业成本\n2. 毛利TTM = Σ(最近4个季度毛利)\n"
        "经济含义：滚动12个月毛利总额\n"
        "符号处理/解读：正值表示有正的毛利，越高盈利能力越强\n"
        "缺失处理：营收或成本数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业年度盈利规模，消除季节性波动"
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
        cost = _get_col(income, ["operating_cost", "营业成本"])

        if revenue is None or cost is None:
            return pd.Series(dtype=float)

        gross_profit = revenue - cost
        series = _ttm(gross_profit)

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
        revenue = ctx.fin_ttm("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin_ttm("operating_revenue")
        cost_ttm = ctx.fin_ttm("operating_cost")
        result = revenue - cost_ttm
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "inc_net_profit_yoy", aliases=["inc_net_profit_year_on_year", "净利润同比增长%"]
)


class NetProfitMarginPctFactor(FactorBase):
    name = "net_profit_margin_pct"
    category = "financial"
    description = "净利润率%（净利润 / 营业收入 * 100）"
    detail = (
        "数据来源：财务指标表 (net_profit_margin)，回退到利润表手动计算\n"
        "构造/计算方法：\n1. 净利润率 = 净利润 / 营业收入\n2. 净利润率% = 净利润率 × 100\n3. 优先取财务指标表net_profit_margin字段，回退手动计算\n"
        "经济含义：净利润率（百分比），衡量企业最终盈利能力\n"
        "符号处理/解读：值越高净利润率越高，综合盈利能力越强\n"
        "缺失处理：优先取财务指标，不可用时回退利润表计算\n"
        "使用场景/局限：核心盈利指标，反映企业成本费用控制综合效果"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "net_profit_margin" in indicators.columns:
            series = (
                pd.to_numeric(indicators["net_profit_margin"], errors="coerce") * 100
            )
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            revenue = _get_col(income, ["total_revenue", "营业总收入"])

        if net_profit is None or revenue is None:
            return pd.Series(dtype=float)

        series = safe_divide(net_profit, revenue) * 100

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
        net_profit = ctx.fin("net_profit")
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(revenue) > 1e-12,
                net_profit / revenue * 100,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_profit_margin_q",
    aliases=["net_profit_margin_q", "净利率(单季)"],
)


class NetProfitRatioFactor(FactorBase):
    name = "net_profit_margin_q"
    category = "financial"
    description = "净利润率(单季) = 净利润 / 营业收入"
    detail = (
        "数据来源：利润表 (income: net_profit, operating_revenue/total_revenue)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. 净利润率(单季) = 净利润 / 营业收入\n2. 单季计算，非TTM口径\n"
        "经济含义：净利润率（单季），衡量企业当季净利润占营收的比例\n"
        "符号处理/解读：值越高单季盈利能力越强\n"
        "缺失处理：净利润或营收缺失时返回空序列\n"
        "使用场景/局限：用于分析单季盈利能力变化，观察季节性波动"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        if "net_profit" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        net_profit = income["net_profit"].astype(float)

        result = safe_divide(net_profit, revenue)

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
        net_profit = ctx.fin("net_profit")
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(revenue) > 1e-12,
                net_profit / revenue,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_profit_ttm",
    aliases=["net_profit_ttm", "净利润TTM"],
)


class NetProfitTTMFactor(FactorBase):
    name = "net_profit_ttm"
    category = "financial"
    description = "净利润TTM = 最近4个季度净利润之和"
    detail = (
        "数据来源：利润表 (income: adjusted_net_profit -> net_profit_parent -> net_profit)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. TTM净利润 = Σ(最近4个季度净利润)\n2. 优先级：扣非净利润 > 归母净利润 > 净利润\n"
        "经济含义：滚动12个月净利润总额，优先使用核心利润口径\n"
        "符号处理/解读：正值表示盈利，负值表示亏损\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景/局限：消除季节性影响，反映年度盈利水平的核心指标"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        col = (
            "adjusted_net_profit"
            if "adjusted_net_profit" in income.columns
            else "net_profit_parent"
            if "net_profit_parent" in income.columns
            else "net_profit"
        )
        if col not in income.columns:
            return pd.Series(dtype=float)

        net_profit = income[col].astype(float)
        result = _ttm(net_profit)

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
        adjusted_np = ctx.fin_ttm("adjusted_net_profit")
        parent_np = ctx.fin_ttm("net_profit_parent")
        net_profit = ctx.fin_ttm("net_profit")
        result = np.where(np.isnan(adjusted_np), parent_np, adjusted_np)
        result = np.where(np.isnan(result), net_profit, result)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("net_working_capital", aliases=["净运营资本"])


class ROEFactor(FactorBase):
    name = "roe"
    category = "financial"
    description = "净资产收益率 = 净利润 / 平均净资产"
    detail = (
        "数据来源：利润表 (income: net_profit)、资产负债表 (balance: total_equity/equity_parent)\n"
        "构造/计算方法：\n1. 平均净资产 = (本期净资产 + 上期净资产) / 2\n2. ROE = 净利润 / 平均净资产\n"
        "经济含义：净资产收益率，衡量股东权益的回报水平\n"
        "符号处理/解读：值越高股东回报越好，是巴菲特最看重的指标之一\n"
        "缺失处理：净利润或净资产缺失时返回空序列\n"
        "使用场景/局限：核心盈利指标，用于衡量企业为股东创造价值的能力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        if net_profit is None:
            return pd.Series(dtype=float)

        equity = _get_col(
            balance, ["total_equity", "equity_parent", "归属于母公司股东的权益"]
        )
        if equity is None:
            return pd.Series(dtype=float)

        common_idx = net_profit.index.intersection(equity.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        net_profit = net_profit.loc[common_idx]
        equity = equity.loc[common_idx]

        avg_equity = (equity + equity.shift(1)) / 2
        result = safe_divide(net_profit, avg_equity)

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
        net_profit = ctx.fin("net_profit")
        equity = ctx.fin("total_equity")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        equity_lag1 = group_shift_n(equity, gl, ng, 1).to_numpy(dtype=float)
        avg_equity = np.where(np.isnan(equity_lag1), equity, (equity + equity_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(avg_equity) > 1e-12, net_profit / avg_equity, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("roe_pct", aliases=["roe_percentage", "ROE%", "净资产收益率%"])


class ROEPctFactor(FactorBase):
    name = "roe_pct"
    category = "financial"
    description = "净资产收益率%（净利润 / 净资产 * 100）"
    detail = (
        "数据来源：财务指标表 (roe)，回退到利润表+资产负债表手动计算\n"
        "构造/计算方法：\n1. 平均净资产 = (本期净资产 + 上期净资产) / 2\n2. 单季ROE = 净利润 / 平均净资产\n3. 年化ROE% = 单季ROE × 4 × 100\n4. 优先取财务指标表roe字段，回退手动计算\n"
        "经济含义：净资产收益率（百分比年化）\n"
        "符号处理/解读：值越高股东回报率越高\n"
        "缺失处理：优先取财务指标，不可用时回退手动计算\n"
        "使用场景/局限：核心盈利指标，杜邦分析的核心"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "roe" in indicators.columns:
            series = pd.to_numeric(indicators["roe"], errors="coerce") * 100
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        total_equity = _get_col(balance, ["total_equity", "股东权益合计", "净资产"])

        if net_profit is None or total_equity is None:
            return pd.Series(dtype=float)

        common_idx = net_profit.index.intersection(total_equity.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        avg_equity = (
            total_equity.loc[common_idx] + total_equity.loc[common_idx].shift(1)
        ) / 2
        # Annualize quarterly ROE to match indicator path
        series = safe_divide(net_profit.loc[common_idx], avg_equity) * 4 * 100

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
        net_profit = ctx.fin("net_profit")
        equity = ctx.fin("total_equity")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        equity_lag1 = group_shift_n(equity, gl, ng, 1).to_numpy(dtype=float)
        avg_equity = np.where(np.isnan(equity_lag1), equity, (equity + equity_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(avg_equity) > 1e-12,
                net_profit / avg_equity * 4 * 100,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("roe_q", aliases=["roe_q", "ROE_Q", "季度ROE"])


class ROATTMFactor(FactorBase):
    name = "roa_ttm"
    category = "financial"
    description = "总资产收益率(TTM) = TTM净利润 / 平均总资产"
    detail = (
        "数据来源：利润表 (income: net_profit)、资产负债表 (balance: total_assets)\n"
        "构造/计算方法：\n1. TTM净利润 = Σ(最近4个季度净利润)\n2. 平均总资产 = (本期总资产 + 4季度前总资产) / 2\n3. ROA_TTM = TTM净利润 / 平均总资产\n"
        "经济含义：总资产收益率(TTM)，衡量年度总资产回报率\n"
        "符号处理/解读：值越高资产回报越好\n"
        "缺失处理：利润或资产数据不足4个季度时返回空序列\n"
        "使用场景/局限：核心盈利指标，用于评估企业整体资产回报能力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        if "net_profit" not in income.columns or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        net_profit = income["net_profit"].astype(float)
        total_assets = balance["total_assets"].astype(float)

        common_idx = net_profit.index.intersection(total_assets.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        net_profit = net_profit.loc[common_idx]
        total_assets = total_assets.loc[common_idx]

        ttm_profit = _ttm(net_profit)
        avg_assets = (total_assets + total_assets.shift(4)) / 2
        result = safe_divide(ttm_profit, avg_assets)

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
        net_profit = ctx.fin("net_profit")
        total_assets = ctx.fin("total_assets")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        ttm_profit = ctx.fin_ttm("net_profit")
        assets_lag4 = group_shift_n(total_assets, gl, ng, 4).to_numpy(dtype=float)
        avg_assets = np.where(
            np.isnan(assets_lag4), total_assets, (total_assets + assets_lag4) / 2
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(avg_assets) > 1e-12, ttm_profit / avg_assets, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "roe",
    aliases=["roe", "ROE", "净资产收益率"],
)


class ROAPctFactor(FactorBase):
    name = "roa_pct"
    category = "financial"
    description = "总资产收益率%（净利润 / 总资产 * 100）"
    detail = (
        "数据来源：财务指标表 (roa)，回退到利润表+资产负债表手动计算\n"
        "构造/计算方法：\n1. 平均总资产 = (本期总资产 + 上期总资产) / 2\n2. 单季ROA = 净利润 / 平均总资产\n3. 年化ROA% = 单季ROA × 4 × 100\n4. 优先取财务指标表roa字段，回退手动计算\n"
        "经济含义：总资产收益率（百分比年化）\n"
        "符号处理/解读：值越高总资产回报率越高\n"
        "缺失处理：优先取财务指标，不可用时回退手动计算\n"
        "使用场景/局限：衡量企业整体资产利用效率"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "roa" in indicators.columns:
            series = pd.to_numeric(indicators["roa"], errors="coerce") * 100
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        total_assets = _get_col(balance, ["total_assets", "资产总计", "总资产"])

        if net_profit is None or total_assets is None:
            return pd.Series(dtype=float)

        common_idx = net_profit.index.intersection(total_assets.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        avg_assets = (
            total_assets.loc[common_idx] + total_assets.loc[common_idx].shift(1)
        ) / 2
        # Annualize quarterly ROA to match indicator path
        series = safe_divide(net_profit.loc[common_idx], avg_assets) * 4 * 100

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
        net_profit = ctx.fin("net_profit")
        total_assets = ctx.fin("total_assets")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        assets_lag1 = group_shift_n(total_assets, gl, ng, 1).to_numpy(dtype=float)
        avg_assets = np.where(
            np.isnan(assets_lag1), total_assets, (total_assets + assets_lag1) / 2
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(avg_assets) > 1e-12,
                net_profit / avg_assets * 4 * 100,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "roa_ttm",
    aliases=["roa_ttm", "ROA", "总资产收益率"],
)


class ROAEBITTTMFactor(FactorBase):
    name = "roa_ebit_ttm"
    category = "financial"
    description = "总资产收益率(TTM, EBIT口径) = TTM息税前利润 / 平均总资产"
    detail = (
        "数据来源：利润表 (income: total_profit)、资产负债表 (balance: total_assets)\n"
        "构造/计算方法：\n1. EBIT(TTM) = 利润总额(TTM)\n2. 平均总资产 = (本期总资产 + 4季度前总资产) / 2\n3. ROA(EBIT_TTM) = TTM利润总额 / 平均总资产\n"
        "经济含义：总资产收益率(EBIT口径)，衡量企业所有资产（不考虑资本结构）的回报率\n"
        "符号处理/解读：值越高总资产盈利效率越好\n"
        "缺失处理：利润或资产数据不足4个季度时返回空序列\n"
        "使用场景/局限：用于比较不同资本结构企业的资产回报水平"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        if (
            "total_profit" not in income.columns
            or "total_assets" not in balance.columns
        ):
            return pd.Series(dtype=float)

        ebit = income["total_profit"].astype(float)
        total_assets = balance["total_assets"].astype(float)

        common_idx = ebit.index.intersection(total_assets.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        ebit = ebit.loc[common_idx]
        total_assets = total_assets.loc[common_idx]

        ttm_ebit = _ttm(ebit)
        avg_assets = (total_assets + total_assets.shift(4)) / 2
        result = safe_divide(ttm_ebit, avg_assets)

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
        total_assets = ctx.fin("total_assets")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        ttm_ebit = ctx.fin_ttm("total_profit")
        assets_lag4 = group_shift_n(total_assets, gl, ng, 4).to_numpy(dtype=float)
        avg_assets = np.where(
            np.isnan(assets_lag4), total_assets, (total_assets + assets_lag4) / 2
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_assets) > 1e-12, ttm_ebit / avg_assets, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("roa_pct", aliases=["roa_percentage", "ROA%", "总资产收益率%"])


class ROICTTMFactor(FactorBase):
    name = "roic_ttm"
    category = "financial"
    description = "投入资本回报率(TTM) = TTM息前税后利润 / 平均投入资本"
    detail = (
        "数据来源：利润表 (income: total_profit)、资产负债表 (balance: total_equity, total_liabilities, accounts_payable)\n"
        "构造/计算方法：\n1. 投入资本 = 净资产 + 总负债 - 应付账款\n2. 平均投入资本 = (本期投入资本 + 4季度前投入资本) / 2\n3. TTM息前税后利润 = Σ(最近4个季度利润总额)\n4. ROIC_TTM = TTM利润总额 / 平均投入资本\n"
        "经济含义：投入资本回报率(TTM)，衡量企业全部投入资本的回报效率\n"
        "符号处理/解读：值越高资本使用效率越好，通常>WACC表示创造价值\n"
        "缺失处理：利润或资本数据不足4个季度时返回空序列\n"
        "使用场景/局限：用于评估企业真实价值创造能力，是衡量护城河的重要指标"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        if (
            "total_profit" not in income.columns
            or "total_equity" not in balance.columns
        ):
            return pd.Series(dtype=float)

        ebit = income["total_profit"].astype(float)
        total_equity = balance["total_equity"].astype(float)
        total_liabilities = balance.get(
            "total_liabilities", pd.Series(np.nan, index=balance.index)
        ).astype(float)
        accounts_payable = balance.get(
            "accounts_payable", pd.Series(0.0, index=balance.index)
        ).astype(float)

        common_idx = ebit.index.intersection(total_equity.index).intersection(
            total_liabilities.index
        )
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        ebit = ebit.loc[common_idx]
        total_equity = total_equity.loc[common_idx]
        total_liabilities = total_liabilities.loc[common_idx]
        accounts_payable = accounts_payable.loc[common_idx]

        invested_capital = total_equity + total_liabilities - accounts_payable
        avg_invested_capital = (invested_capital + invested_capital.shift(4)) / 2

        ttm_ebit = _ttm(ebit)
        result = safe_divide(ttm_ebit, avg_invested_capital)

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
        equity = ctx.fin("total_equity")
        liabilities = ctx.fin("total_liabilities")
        accounts_payable = ctx.fin("accounts_payable")
        invested_capital = equity + liabilities - accounts_payable
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        ttm_ebit = ctx.fin_ttm("total_profit")
        ic_lag4 = group_shift_n(invested_capital, gl, ng, 4).to_numpy(dtype=float)
        avg_ic = np.where(
            np.isnan(ic_lag4), invested_capital, (invested_capital + ic_lag4) / 2
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_ic) > 1e-12, ttm_ebit / avg_ic, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("sale_expense_ttm", aliases=["销售费用TTM"])


class RNOATTMFactor(FactorBase):
    name = "rnoa_ttm"
    category = "financial"
    description = "净经营资产收益率(TTM) = TTM经营利润 / 平均净经营资产"
    detail = (
        "数据来源：利润表 (income: total_profit/net_profit)、资产负债表 (balance: total_assets, current_liabilities)\n"
        "构造/计算方法：\n1. 净经营资产(NOA) ≈ 总资产 - 流动负债\n2. TTM经营利润 = Σ(最近4个季度经营利润)\n3. 平均NOA = (本期NOA + 4季度前NOA) / 2\n4. RNOA = TTM经营利润 / 平均NOA\n"
        "经济含义：净经营资产收益率(RNOA)，衡量经营资产创造利润的效率\n"
        "符号处理/解读：值越高经营资产盈利效率越高\n"
        "缺失处理：利润或资产数据不足4个季度时返回空序列\n"
        "使用场景/局限：用于分析经营活动盈利效率，杜邦分析核心指标"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        if "total_profit" in income.columns:
            operating_profit = income["total_profit"].astype(float)
        elif "net_profit" in income.columns:
            operating_profit = income["net_profit"].astype(float)
        else:
            return pd.Series(dtype=float)

        if (
            "total_assets" not in balance.columns
            or "current_liabilities" not in balance.columns
        ):
            return pd.Series(dtype=float)

        total_assets = balance["total_assets"].astype(float)
        current_liabilities = balance["current_liabilities"].astype(float)

        common_idx = operating_profit.index.intersection(total_assets.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        operating_profit = operating_profit.loc[common_idx]
        total_assets = total_assets.loc[common_idx]
        current_liabilities = current_liabilities.loc[common_idx]

        # Standard approximation: NOA ≈ Total Assets - Current Liabilities
        net_operating_assets = total_assets - current_liabilities

        ttm_op_profit = _ttm(operating_profit)
        avg_noa = (net_operating_assets + net_operating_assets.shift(4)) / 2
        result = safe_divide(ttm_op_profit, avg_noa)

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
        total_assets = ctx.fin("total_assets")
        current_liabilities = ctx.fin("current_liabilities")
        net_operating_assets = total_assets - current_liabilities
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import (
            group_shift_n,
        )

        ttm_op_profit = ctx.fin_ttm("total_profit")
        noa_lag4 = group_shift_n(net_operating_assets, gl, ng, 4).to_numpy(dtype=float)
        avg_noa = np.where(
            np.isnan(noa_lag4),
            net_operating_assets,
            (net_operating_assets + noa_lag4) / 2,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_noa) > 1e-12, ttm_op_profit / avg_noa, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "roa_ebit_ttm",
)


class ROEQFactor(FactorBase):
    name = "roe_q"
    category = "financial"
    description = "季度ROE（年化）= 单季归母净利润 * 4 / 平均净资产"
    detail = (
        "数据来源：利润表 (income: net_profit_parent)、资产负债表 (balance: total_equity/equity_parent)\n"
        "构造/计算方法：\n"
        "1. 单季归母净利润 = 去累计化处理（Q1直接取值，Q2/Q3/Q4 = 当期累计值 - 上期累计值）\n"
        "2. 平均净资产 = (本期净资产 + 上期净资产) / 2\n"
        "3. ROE_Q = 单季归母净利润 × 4 / 平均净资产（年化）\n"
        "经济含义：季度净资产收益率（年化），反映单季度股东权益回报水平\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景：用于分析季度盈利波动，较TTM指标更灵敏"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(
            income,
            [
                "net_profit_parent",
                "归属于母公司股东的净利润",
                "归母净利润",
                "net_profit",
                "净利润",
            ],
        )
        if net_profit is None:
            return pd.Series(dtype=float)

        equity = _get_col(
            balance, ["total_equity", "equity_parent", "归属于母公司股东的权益"]
        )
        if equity is None:
            return pd.Series(dtype=float)

        common_idx = net_profit.index.intersection(equity.index)
        if len(common_idx) < 1:
            return pd.Series(dtype=float)

        net_profit = net_profit.loc[common_idx]
        equity = equity.loc[common_idx]

        is_q1 = net_profit.index.month == 3
        single_q_np = net_profit.diff()
        single_q_np[is_q1] = net_profit[is_q1]

        avg_equity = (equity + equity.shift(1)) / 2
        result = safe_divide(single_q_np, avg_equity) * 4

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
        np_profit = ctx.fin("net_profit_parent")
        te = ctx.fin("total_equity")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import (
            _decumulate_quarterly,
            group_shift_n,
        )

        decum_np = _decumulate_quarterly(np_profit, gl, ng, ctx.report_months, np.nan)
        te_lag1 = group_shift_n(te, gl, ng, 1).to_numpy(dtype=float)
        avg_eq = np.where(np.isnan(te_lag1), te, (te + te_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_eq) > 1e-12, decum_np / avg_eq * 4, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("roa_q", aliases=["roa_q", "ROA_Q", "季度ROA"])


class ROAQFactor(FactorBase):
    name = "roa_q"
    category = "financial"
    description = "季度ROA（年化）= 单季净利润 * 4 / 平均总资产"
    detail = (
        "数据来源：利润表 (income: net_profit)、资产负债表 (balance: total_assets)\n"
        "构造/计算方法：\n"
        "1. 单季净利润 = 去累计化处理（Q1直接取值，Q2/Q3/Q4 = 当期累计值 - 上期累计值）\n"
        "2. 平均总资产 = (本期总资产 + 上期总资产) / 2\n"
        "3. ROA_Q = 单季净利润 × 4 / 平均总资产（年化）\n"
        "经济含义：季度总资产收益率（年化），反映单季度资产回报水平\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景：用于分析季度盈利波动，较TTM指标更灵敏"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(
            income,
            ["net_profit", "净利润", "net_profit_parent", "归属于母公司股东的净利润"],
        )
        if net_profit is None:
            return pd.Series(dtype=float)

        total_assets = _get_col(balance, ["total_assets", "资产总计", "总资产"])
        if total_assets is None:
            return pd.Series(dtype=float)

        common_idx = net_profit.index.intersection(total_assets.index)
        if len(common_idx) < 1:
            return pd.Series(dtype=float)

        net_profit = net_profit.loc[common_idx]
        total_assets = total_assets.loc[common_idx]

        is_q1 = net_profit.index.month == 3
        single_q_np = net_profit.diff()
        single_q_np[is_q1] = net_profit[is_q1]

        avg_assets = (total_assets + total_assets.shift(1)) / 2
        result = safe_divide(single_q_np, avg_assets) * 4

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
        np_profit = ctx.fin("net_profit")
        ta = ctx.fin("total_assets")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import (
            _decumulate_quarterly,
            group_shift_n,
        )

        decum_np = _decumulate_quarterly(np_profit, gl, ng, ctx.report_months, np.nan)
        ta_lag1 = group_shift_n(ta, gl, ng, 1).to_numpy(dtype=float)
        avg_ta = np.where(np.isnan(ta_lag1), ta, (ta + ta_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_ta) > 1e-12, decum_np / avg_ta * 4, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "roic_ttm",
    aliases=["roic_ttm", "ROIC", "投入资本回报率"],
)


class OperatingProfitTTMFactor(FactorBase):
    name = "operating_profit_ttm"
    category = "financial"
    description = "营业利润TTM = 最近4个季度营业利润之和"
    detail = (
        "数据来源：利润表 (income: operating_profit)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. TTM营业利润 = Σ(最近4个季度营业利润)\n"
        "经济含义：滚动12个月营业利润总额，反映企业核心业务的年度盈利水平\n"
        "符号处理/解读：正值表示主营业务盈利\n"
        "缺失处理：营业利润字段不存在时返回空序列\n"
        "使用场景/局限：用于分析核心业务年度盈利水平，消除季节性波动"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty or "operating_profit" not in income.columns:
            return pd.Series(dtype=float)

        operating_profit = income["operating_profit"].astype(float)
        result = _ttm(operating_profit)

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
        result = ctx.fin_ttm("operating_profit")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "operating_revenue_per_share", aliases=["operating_revenue_per_share", "每股营收"]
)


