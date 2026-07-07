"""
Leverage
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


class NetDebtFactor(FactorBase):
    name = "net_debt"
    category = "financial"
    description = "净债务 = 总债务 - 期末现金及现金等价物余额"
    detail = (
        "数据来源：资产负债表 (balance: short_term_loan, long_term_debt, bonds_payable, cash_equivalents)\n"
        "构造/计算方法：\n1. 总债务 = 短期借款 + 长期借款 + 应付债券\n2. 净债务 = 总债务 - 货币资金\n"
        "经济含义：企业净负债，即带息债务扣除现金后的净额\n"
        "符号处理/解读：正值表示净负债状态，负值表示净现金状态（现金充裕覆盖全部债务）\n"
        "缺失处理：债务或现金数据缺失时返回空序列\n"
        "使用场景/局限：用于评估企业真实偿债能力和财务弹性"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        short_term_loan = _get_col(balance, ["short_term_loan", "短期借款"])
        long_term_loan = _get_col(
            balance, ["long_term_debt", "LONG_LOAN", "long_term_loan", "长期借款"]
        )
        bonds_payable = _get_col(balance, ["bonds_payable", "BOND_PAYABLE", "应付债券"])

        components = []
        if short_term_loan is not None:
            components.append(short_term_loan)
        if long_term_loan is not None:
            components.append(long_term_loan)
        if bonds_payable is not None:
            components.append(bonds_payable)

        if not components:
            return pd.Series(dtype=float)

        total_debt = pd.concat(components, axis=1).sum(axis=1)

        cash = _get_col(
            balance,
            ["cash_equivalents", "cash_and_equivalents", "monetary_fund", "货币资金"],
        )
        if cash is None:
            return pd.Series(dtype=float)

        common_idx = total_debt.index.intersection(cash.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = total_debt.loc[common_idx] - cash.loc[common_idx]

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
        short_term_loan = np.nan_to_num(ctx.fin("short_term_loan"), nan=0.0)
        long_term_loan = np.nan_to_num(ctx.fin("long_term_debt"), nan=0.0)
        bonds_payable = np.nan_to_num(ctx.fin("bonds_payable"), nan=0.0)
        cash = ctx.fin("cash_equivalents")
        result = short_term_loan + long_term_loan + bonds_payable - cash
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_finance_cash_flow_ttm", aliases=["筹资活动现金流量净额TTM"]
)


class NetWorkingCapitalFactor(FactorBase):
    name = "net_working_capital"
    category = "financial"
    description = "净运营资本 = 流动资产 - 流动负债"
    detail = (
        "数据来源：资产负债表 (balance: current_assets, current_liabilities)\n"
        "构造/计算方法：\n1. 净运营资本 = 流动资产合计 - 流动负债合计\n"
        "经济含义：净营运资本，衡量企业短期偿债能力和运营资金充裕度\n"
        "符号处理/解读：正值表示营运资金充裕，短期偿债能力强；负值可能面临流动性压力\n"
        "缺失处理：流动资产或流动负债数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业短期偿债能力和流动性风险"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        current_assets = _get_col(
            balance,
            ["total_current_assets", "current_assets", "流动资产合计", "流动资产"],
        )
        current_liabilities = _get_col(
            balance,
            [
                "current_liabilities",
                "total_current_liabilities",
                "流动负债合计",
                "流动负债",
            ],
        )

        if current_assets is None or current_liabilities is None:
            return pd.Series(dtype=float)

        common_idx = current_assets.index.intersection(current_liabilities.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = current_assets.loc[common_idx] - current_liabilities.loc[common_idx]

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
        current_assets = ctx.fin("total_current_assets")
        current_liabilities = ctx.fin("current_liabilities")
        result = current_assets - current_liabilities
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("non_operating_net_profit_ttm", aliases=["营业外收支净额TTM"])


class InterestCarryCurrentLiabilityFactor(FactorBase):
    name = "interest_carry_current_liability"
    category = "financial"
    description = "带息流动负债 = 流动负债合计 - 无息流动负债"
    detail = (
        "数据来源：资产负债表 (balance: current_liabilities)、无息流动负债因子\n"
        "构造/计算方法：\n1. 带息流动负债 = 流动负债合计 - 无息流动负债\n"
        "经济含义：带息流动负债，即短期负债中需要支付利息的部分\n"
        "符号处理/解读：值越高短期有息负债越多，短期偿债压力越大\n"
        "缺失处理：流动负债或无息流动负债数据缺失时返回空序列\n"
        "使用场景/局限：用于短期偿债能力分析和有息负债结构分析"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        current_liability = _get_col(
            balance,
            [
                "current_liabilities",
                "total_current_liabilities",
                "流动负债合计",
                "流动负债",
            ],
        )
        if current_liability is None:
            return pd.Series(dtype=float)

        ifcl_factor = FactorRegistry.get("interest_free_current_liability")
        if ifcl_factor is None:
            return pd.Series(dtype=float)

        ifcl = ifcl_factor.compute(symbol, end_date=None, **kwargs)
        if ifcl.empty:
            return pd.Series(dtype=float)

        common_idx = current_liability.index.intersection(ifcl.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = current_liability.loc[common_idx] - ifcl.loc[common_idx]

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
        current_liab = ctx.fin("current_liabilities")
        ifcl = (
            ctx.fin("notes_payable")
            + ctx.fin("accounts_payable")
            + ctx.fin("advance_receipts")
            + ctx.fin("contract_liability")
            + ctx.fin("tax_payable")
            + ctx.fin("interest_payable")
            + ctx.fin("other_payable")
            + ctx.fin("other_current_liability")
        )
        result = current_liab - ifcl
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("interest_free_current_liability", aliases=["无息流动负债"])


class InterestFreeCurrentLiabilityFactor(FactorBase):
    name = "interest_free_current_liability"
    category = "financial"
    description = "无息流动负债 = 应付票据+应付账款+预收账款+应交税费+应付利息+其他应付款+其他流动负债"
    detail = (
        "数据来源：资产负债表 (balance: notes_payable, accounts_payable, advance_receipts/contract_liability, tax_payable, interest_payable, other_payable, other_current_liability)\n"
        "构造/计算方法：\n1. 无息流动负债 = 应付票据 + 应付账款 + 预收账款/合同负债 + 应交税费 + 应付利息 + 其他应付款 + 其他流动负债\n2. 各字段逐一查找累加\n"
        "经济含义：企业无须支付利息的流动负债总额（经营负债），主要来自供应链占款\n"
        "符号处理/解读：值越高无息负债占用资金越多，说明企业对上下游议价能力强\n"
        "缺失处理：无任何可用字段时返回空序列\n"
        "使用场景/局限：用于分析企业营运资金管理和供应链议价能力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        components = []
        for candidates in [
            ["notes_payable", "NOTE_PAYABLE", "应付票据"],
            ["accounts_payable", "ACCOUNTS_PAYABLE", "应付账款"],
            [
                "advance_receipts",
                "contract_liability",
                "CONTRACT_LIAB",
                "预收账款",
                "合同负债",
            ],
            ["tax_payable", "TAX_PAYABLE", "应交税费"],
            ["interest_payable", "应付利息"],
            ["other_payable", "其他应付款"],
            ["other_current_liability", "其他流动负债"],
        ]:
            col = _get_col(balance, candidates)
            if col is not None:
                components.append(col)

        if not components:
            return pd.Series(dtype=float)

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
        result = (
            ctx.fin("notes_payable")
            + ctx.fin("accounts_payable")
            + ctx.fin("advance_receipts")
            + ctx.fin("contract_liability")
            + ctx.fin("tax_payable")
            + ctx.fin("interest_payable")
            + ctx.fin("other_payable")
            + ctx.fin("other_current_liability")
        )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "inventory_turnover",
    aliases=["inventory_turnover", "存货周转率"],
)


class FinancialLiabilityFactor(FactorBase):
    name = "financial_liability"
    category = "financial"
    description = "金融负债 = (流动负债合计-无息流动负债)+(长期借款+应付债券)"
    detail = (
        "数据来源：资产负债表 (balance: current_liabilities, long_term_debt, bonds_payable)、无息流动负债因子\n"
        "构造/计算方法：\n1. 带息流动负债 = 流动负债合计 - 无息流动负债\n2. 长期借款 = 长期借款字段（若有）\n3. 应付债券 = 应付债券字段（若有）\n4. 金融负债 = 带息流动负债 + 长期借款 + 应付债券\n"
        "经济含义：企业带息负债总额（金融负债），即需要支付利息的负债部分\n"
        "符号处理/解读：值越高财务杠杆越大，偿债压力越大\n"
        "缺失处理：流动负债或无息流动负债数据缺失时返回空序列\n"
        "使用场景/局限：用于区分经营负债与金融负债，计算净金融负债"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        current_liability = _get_col(
            balance,
            [
                "current_liabilities",
                "total_current_liabilities",
                "流动负债合计",
                "流动负债",
            ],
        )
        if current_liability is None:
            return pd.Series(dtype=float)

        ifcl_factor = FactorRegistry.get("interest_free_current_liability")
        if ifcl_factor is None:
            return pd.Series(dtype=float)

        ifcl = ifcl_factor.compute(symbol, end_date=None, **kwargs)

        long_term_loan = _get_col(
            balance, ["long_term_debt", "LONG_LOAN", "long_term_loan", "长期借款"]
        )
        bonds_payable = _get_col(balance, ["bonds_payable", "BOND_PAYABLE", "应付债券"])

        interest_debt = current_liability.copy()
        if not ifcl.empty:
            common_idx1 = current_liability.index.intersection(ifcl.index)
            if len(common_idx1) > 0:
                interest_debt.loc[common_idx1] = (
                    current_liability.loc[common_idx1] - ifcl.loc[common_idx1]
                )

        long_term_debt = pd.Series(dtype=float, index=current_liability.index)
        if long_term_loan is not None:
            long_term_debt = long_term_debt.add(long_term_loan, fill_value=0)
        if bonds_payable is not None:
            long_term_debt = long_term_debt.add(bonds_payable, fill_value=0)

        series = interest_debt.add(long_term_debt, fill_value=0)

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
        current_liab = ctx.fin("current_liabilities")
        ifcl = (
            ctx.fin("notes_payable")
            + ctx.fin("accounts_payable")
            + ctx.fin("advance_receipts")
            + ctx.fin("contract_liability")
            + ctx.fin("tax_payable")
            + ctx.fin("interest_payable")
            + ctx.fin("other_payable")
            + ctx.fin("other_current_liability")
        )
        interest_debt = current_liab - ifcl
        long_term_debt = np.nan_to_num(
            ctx.fin("long_term_debt"), nan=0.0
        ) + np.nan_to_num(ctx.fin("bonds_payable"), nan=0.0)
        result = interest_debt + long_term_debt
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "financing_cash_growth_rate", aliases=["筹资活动现金流量净额增长率"]
)


class OperatingLiabilityFactor(FactorBase):
    name = "operating_liability"
    category = "financial"
    description = "经营性负债 = 总负债 - 金融负债"
    detail = (
        "数据来源：资产负债表 (balance: total_liability)、金融负债因子 (financial_liability)\n"
        "构造/计算方法：\n1. 经营性负债 = 总负债 - 金融负债\n"
        "经济含义：经营性负债，企业经营活动中自然形成的负债（如应付账款、预收款项）\n"
        "符号处理/解读：值越高经营性负债越多，说明企业占用上下游资金能力强\n"
        "缺失处理：总负债或金融负债因子缺失时返回空序列\n"
        "使用场景/局限：用于区分经营负债与金融负债，评估企业真实杠杆水平"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        total_liability = _get_col(balance, ["total_liability", "负债合计", "总负债"])
        if total_liability is None:
            return pd.Series(dtype=float)

        fl_factor = FactorRegistry.get("financial_liability")
        if fl_factor is None:
            return pd.Series(dtype=float)

        financial_liability = fl_factor.compute(symbol, end_date=None, **kwargs)
        if financial_liability.empty:
            return pd.Series(dtype=float)

        common_idx = total_liability.index.intersection(financial_liability.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = total_liability.loc[common_idx] - financial_liability.loc[common_idx]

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
        total_liability = ctx.fin("total_liabilities")
        current_liab = ctx.fin("current_liabilities")
        ifcl = (
            ctx.fin("notes_payable")
            + ctx.fin("accounts_payable")
            + ctx.fin("advance_receipts")
            + ctx.fin("contract_liability")
            + ctx.fin("tax_payable")
            + ctx.fin("interest_payable")
            + ctx.fin("other_payable")
            + ctx.fin("other_current_liability")
        )
        interest_debt = current_liab - ifcl
        long_term_debt = np.nan_to_num(
            ctx.fin("long_term_debt"), nan=0.0
        ) + np.nan_to_num(ctx.fin("bonds_payable"), nan=0.0)
        financial_liability = interest_debt + long_term_debt
        result = total_liability - financial_liability
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================================
# 估值比率类因子
# ============================================================================


@FactorRegistry.register("operating_profit_per_share", aliases=["每股营业利润"])


class NetInterestExpenseFactor(FactorBase):
    name = "net_interest_expense"
    category = "financial"
    description = "净利息费用 = 利息支出 - 利息收入"
    detail = (
        "数据来源：利润表 (income: interest_expense/利息支出, interest_income/利息收入)\n"
        "构造/计算方法：\n1. 净利息费用 = 利息支出 - 利息收入\n"
        "经济含义：企业净利息费用，反映了融资成本减去利息收入后的净额\n"
        "符号处理/解读：正值表示净利息支出（融资成本为主），负值表示净利息收入（现金充裕型）\n"
        "缺失处理：利息支出或利息收入字段缺失时返回空序列\n"
        "使用场景/局限：用于分析企业融资成本和现金管理效益"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        interest_expense = _get_col(income, ["interest_expense", "利息支出"])
        interest_income = _get_col(income, ["interest_income", "利息收入"])

        if interest_expense is None or interest_income is None:
            return pd.Series(dtype=float)

        series = interest_expense - interest_income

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
        interest_expense = ctx.fin("interest_expense")
        interest_income = ctx.fin("interest_income")
        result = interest_expense - interest_income
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_invest_cash_flow_ttm", aliases=["投资活动现金流量净额TTM"]
)


class AltmanZFactor(FactorBase):
    name = "altman_z"
    category = "quality"
    description = "Altman Z-Score 破产风险评分"
    detail = (
        "数据来源：从 FactorRegistry 获取 5 个 Z-Score 子因子\n"
        "构造/计算方法：\n"
        "1. A = WorkingCapital / TotalAssets\n"
        "2. B = RetainedEarnings / TotalAssets\n"
        "3. C = EBIT / TotalAssets\n"
        "4. D = MarketCap / TotalLiabilities\n"
        "5. E = Sales / TotalAssets\n"
        "Z = 1.2*A + 1.4*B + 3.3*C + 0.6*D + 0.999*E\n"
        "经济含义：Z-Score < 1.8 表示破产风险高，> 3.0 表示安全\n"
        "缺失处理：任一子因子缺失时该时间点置为NaN\n"
    )

    _SUB_FACTOR_KEYS: ClassVar[list[str]] = [
        "net_working_capital",
        "retained_earnings",
        "ebit",
    ]
    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw) if not balance_raw.empty else pd.DataFrame()
        if balance.empty or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)
        ta = balance["total_assets"].astype(float)

        weights = {"net_working_capital": 1.2, "retained_earnings": 1.4, "ebit": 3.3}
        series_list = []
        for key in self._SUB_FACTOR_KEYS:
            factor = FactorRegistry.get(key)
            if factor is None:
                continue
            s = factor.compute(symbol, end_date=end_date, **kwargs)
            if s.empty:
                continue
            common = s.index.intersection(ta.index)
            if len(common) == 0:
                continue
            ratio = safe_divide(s.loc[common], ta.loc[common])
            series_list.append(ratio * weights[key])

        if not series_list:
            return pd.Series(dtype=float)

        result = pd.concat(series_list, axis=1).sum(axis=1, min_count=1)
        tl = balance.get("total_liabilities")
        if tl is not None and not tl.empty:
            tl = tl.astype(float)
            val_df = self.data_source.get_valuation(symbol, end_date=end_date)
            if val_df is not None and not val_df.empty and "market_cap" in val_df.columns:
                mc = val_df["market_cap"]
                common = mc.index.intersection(tl.index)
                d_ratio = safe_divide(mc.loc[common], tl.loc[common]) * 0.6
                result = result.add(d_ratio, fill_value=0)

            rev_factor = FactorRegistry.get("total_operating_revenue_ttm")
            if rev_factor is not None:
                rev = rev_factor.compute(symbol, end_date=end_date, **kwargs)
                if not rev.empty:
                    common = rev.index.intersection(ta.index)
                    e_ratio = safe_divide(rev.loc[common], ta.loc[common]) * 0.999
                    result = result.add(e_ratio, fill_value=0)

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
        results = []
        for sym in symbols:
            s = self.compute(sym, end_date=end_date, **kwargs)
            if not s.empty:
                s.name = sym
                results.append(s)
        if not results:
            return pd.DataFrame()
        result = pd.concat(results, axis=1)
        if start_date:
            result = result.loc[result.index >= pd.Timestamp(start_date)]
        return result


__all__ = [
    # 综合评分
    "AltmanZFactor",
    # TTM 类基础因子
    "NetWorkingCapitalFactor",
    "TotalOperatingRevenueTTMFactor",
    "OperatingProfitTTMFactor",
    "NetOperateCashFlowTTMFactor",
    "OperatingRevenueTTMFactor",
    "SaleExpenseTTMFactor",
    "DevelopmentExpenditureTTMFactor",
    "GrossProfitTTMFactor",
    "NonOperatingNetProfitTTMFactor",
    "NetInvestCashFlowTTMFactor",
    "FinancialExpenseTTMFactor",
    "AdministrationExpenseTTMFactor",
    "NetInterestExpenseFactor",
    "ValueChangeProfitTTMFactor",
    "TotalProfitTTMFactor",
    "NetFinanceCashFlowTTMFactor",
    "NetProfitTTMFactor",
    "OperateNetIncomeFactor",
    "EBITDAFactor",
    "AssetImpairmentLossTTMFactor",
    "NpParentCompanyOwnersTTMFactor",
    "OperatingCostTTMFactor",
    "NonRecurringGainLossFactor",
    "GoodsSaleCashTTMFactor",
    # 资产负债类
    "InterestFreeCurrentLiabilityFactor",
    "InterestCarryCurrentLiabilityFactor",
    "EBITFactor",
    "NetDebtFactor",
    "RetainedEarningsFactor",
    "FinancialAssetsFactor",
    "OperatingAssetsFactor",
    "FinancialLiabilityFactor",
    "OperatingLiabilityFactor",
    # 估值比率类
    "CashFlowToPriceRatioFactor",
    # 成长因子扩展
    "NetOperateCashflowGrowthRateFactor",
    "TotalProfitGrowthRateFactor",
    "FinancingCashGrowthRateFactor",
    "NetAssetGrowthRateFactor",
    "PEGFactor",
    "IncNetProfitYOYFactor",
    "IncOpProfitYOYFactor",
    "IncReturnFactor",
    "IncRevenueYOYFactor",
    "IncTotalRevenueYOYFactor",
    # 每股因子扩展
    "CashAndEquivalentsPerShareFactor",
    "SurplusReserveFundPerShareFactor",
    "RetainedProfitPerShareFactor",
    "OperatingRevenuePerShareTTMFactor",
    "NetAssetPerShareFactor",
    "RetainedEarningsPerShareFactor",
    "OperatingProfitPerShareTTMFactor",
    "EPSTTMFactor",
    "CashflowPerShareTTMFactor",
    "OperatingProfitPerShareFactor",
    "CapitalReserveFundPerShareFactor",
    "AdjustedProfitFactor",
    "AdjustedProfitPerShareFactor",
    "NetOperateCashFlowPerShareFactor",
    "OperatingRevenuePerShareFactor",
    "TotalOperatingCostPerShareFactor",
    "NetAssetsPerShareFactor",
    # 周转率类
    "AccountReceivableTurnoverFactor",
    "AccountsPayableTurnoverDaysFactor",
    "InventoryTurnoverFactor",
    "InventoryTurnoverDaysFactor",
    "TotalAssetTurnoverFactor",
    "OperatingCycleFactor",
    # 利润率类
    "GrossIncomeRatioFactor",
    "GrossProfitMarginPctFactor",
    "NetProfitMarginPctFactor",
    "NetProfitRatioFactor",
    # ROE/ROA/ROIC
    "ROEFactor",
    "ROEPctFactor",
    "ROATTMFactor",
    "ROAPctFactor",
    "ROAEBITTTMFactor",
    "ROICTTMFactor",
    "RNOATTMFactor",
    "ROEQFactor",
    "ROAQFactor",
    # 现金流比率
    "OCFTOOpProfitFactor",
    "OCFTORevenueFactor",
    # EPS
    "EPSFactor",
    # 预测类
    "ShortTermPredictedEarningsGrowthFactor",
    "LongTermPredictedEarningsGrowthFactor",
    "PredictedEarningsToPriceRatioFactor",
]


class FinancialAssetsFactor(FactorBase):
    name = "financial_assets"
    category = "financial"
    description = "金融资产 = 货币资金 + 交易性金融资产 + 应收票据 + 应收利息 + 应收股利 + 可供出售金融资产 + 持有至到期投资"
    detail = (
        "数据来源：资产负债表 (balance: cash_equivalents, trading_financial_assets, notes_receivable, interest_receivable, dividends_receivable, available_for_sale_financial_assets, held_to_maturity_investments)\n"
        "构造/计算方法：\n1. 金融资产 = 货币资金 + 交易性金融资产 + 应收票据 + 应收利息 + 应收股利 + 可供出售金融资产 + 持有至到期投资\n2. 各字段逐一查找累加，缺失的字段不纳入\n"
        "经济含义：企业持有的金融类资产总额，区别于生产经营用资产\n"
        "符号处理/解读：值越高金融资产配置越多，需结合企业性质判断合理性\n"
        "缺失处理：无任何可用字段时返回空序列；部分字段缺失时不纳入累加\n"
        "使用场景/局限：用于区分经营资产与金融资产，是计算净经营资产(NOA)的基础"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        components = []
        for candidates in [
            ["cash_equivalents", "MONETARYFUNDS", "monetary_fund", "货币资金"],
            ["trading_financial_assets", "TRADE_FINASSET", "交易性金融资产"],
            ["notes_receivable", "NOTE_RECE", "应收票据"],
            ["interest_receivable", "INTEREST_RECE", "应收利息"],
            ["dividends_receivable", "DIVIDEND_RECE", "应收股利"],
            [
                "available_for_sale_financial_assets",
                "AVAILABLE_SALE_FINASSET",
                "可供出售金融资产",
            ],
            ["held_to_maturity_investments", "HOLD_MATURITY_INVEST", "持有至到期投资"],
        ]:
            col = _get_col(balance, candidates)
            if col is not None:
                components.append(col)

        if not components:
            return pd.Series(dtype=float)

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
        result = (
            np.nan_to_num(ctx.fin("cash_equivalents"), nan=0.0)
            + np.nan_to_num(ctx.fin("trading_financial_assets"), nan=0.0)
            + np.nan_to_num(ctx.fin("notes_receivable"), nan=0.0)
            + np.nan_to_num(ctx.fin("interest_receivable"), nan=0.0)
            + np.nan_to_num(ctx.fin("dividends_receivable"), nan=0.0)
            + np.nan_to_num(ctx.fin("available_for_sale_financial_assets"), nan=0.0)
            + np.nan_to_num(ctx.fin("held_to_maturity_investments"), nan=0.0)
        )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "financial_expense_ttm",
    aliases=["financial_expense_ttm", "财务费用TTM"],
)


class OperatingAssetsFactor(FactorBase):
    name = "operating_assets"
    category = "financial"
    description = "经营性资产 = 总资产 - 金融资产"
    detail = (
        "数据来源：资产负债表 (balance: total_assets)、金融资产因子 (financial_assets)\n"
        "构造/计算方法：\n1. 经营性资产 = 总资产 - 金融资产\n"
        "经济含义：经营性资产，企业从事生产经营活动所需的资产总额\n"
        "符号处理/解读：值越高经营资产规模越大，反映实体经营投入\n"
        "缺失处理：总资产或金融资产因子缺失时返回空序列\n"
        "使用场景/局限：用于区分经营资产与金融资产，是计算净经营资产的基础"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        total_assets = _get_col(balance, ["total_assets", "资产总计", "总资产"])
        if total_assets is None:
            return pd.Series(dtype=float)

        fa_factor = FactorRegistry.get("financial_assets")
        if fa_factor is None:
            return pd.Series(dtype=float)

        financial_assets = fa_factor.compute(symbol, end_date=None, **kwargs)
        if financial_assets.empty:
            return pd.Series(dtype=float)

        common_idx = total_assets.index.intersection(financial_assets.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = total_assets.loc[common_idx] - financial_assets.loc[common_idx]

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
        total_assets = ctx.fin("total_assets")
        financial_assets = (
            np.nan_to_num(ctx.fin("cash_equivalents"), nan=0.0)
            + np.nan_to_num(ctx.fin("trading_financial_assets"), nan=0.0)
            + np.nan_to_num(ctx.fin("notes_receivable"), nan=0.0)
            + np.nan_to_num(ctx.fin("interest_receivable"), nan=0.0)
            + np.nan_to_num(ctx.fin("dividends_receivable"), nan=0.0)
            + np.nan_to_num(ctx.fin("available_for_sale_financial_assets"), nan=0.0)
            + np.nan_to_num(ctx.fin("held_to_maturity_investments"), nan=0.0)
        )
        result = total_assets - financial_assets
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("operating_cost_ttm", aliases=["营业成本TTM"])


