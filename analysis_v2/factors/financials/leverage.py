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

@FactorRegistry.register("financial_liability", aliases=["金融负债"])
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

@FactorRegistry.register("interest_carry_current_liability", aliases=["带息流动负债"])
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

@FactorRegistry.register("operating_liability", aliases=["经营性负债"])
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

@FactorRegistry.register("altman_z", aliases=["ALTMAN_Z", "AltmanZ", "Z-Score"])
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
