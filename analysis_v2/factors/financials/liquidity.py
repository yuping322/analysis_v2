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

@FactorRegistry.register(
    "account_receivable_turnover",
    aliases=["account_receivable_turnover", "应收账款周转率"],
)
class AccountReceivableTurnoverFactor(_SerialComputeBatchMixin, FactorBase):
    name = "account_receivable_turnover"
    category = "financial"
    description = "应收账款周转率 = 营业收入 / 平均应收账款"
    detail = (
        "数据来源：利润表 (income: operating_revenue)、资产负债表 (balance: accounts_receivable)\n"
        "构造/计算方法：\n1. 平均应收账款 = (本期应收账款 + 上期应收账款) / 2\n2. 应收账款周转率 = 营业收入 / 平均应收账款\n"
        "经济含义：衡量企业收回应收账款的效率，反映信用政策和回款能力\n"
        "符号处理/解读：值越高说明回款速度越快，营运能力越强；需结合行业特征判断\n"
        "缺失处理：营业收入或应收账款数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业应收账款管理效率，不同行业差异较大"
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

        revenue = _get_revenue(income)
        if revenue is None or "accounts_receivable" not in balance.columns:
            return pd.Series(dtype=float)

        ar = balance["accounts_receivable"].astype(float)

        common_idx = revenue.index.intersection(ar.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        ar = ar.loc[common_idx]

        avg_ar = (ar + ar.shift(1)) / 2
        result = safe_divide(revenue, avg_ar)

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
        ar = ctx.fin("accounts_receivable")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n_periods

        ar_lag1 = group_shift_n_periods(ar, gl, ng, ctx.report_months, 1).to_numpy(dtype=float)
        avg_ar = np.where(np.isnan(ar_lag1), ar, (ar + ar_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_ar) > 1e-12, revenue / avg_ar, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register(
    "accounts_payable_turnover_days",
    aliases=["accounts_payable_turnover_days", "应付账款周转天数"],
)
class AccountsPayableTurnoverDaysFactor(_SerialComputeBatchMixin, FactorBase):
    name = "accounts_payable_turnover_days"
    category = "financial"
    description = "应付账款周转天数 = 360 / (营业成本 / 平均应付账款)"
    detail = (
        "数据来源：利润表 (income: operating_cost)、资产负债表 (balance: accounts_payable)\n"
        "构造/计算方法：\n1. 平均应付账款 = (本期应付账款 + 上期应付账款) / 2\n2. 应付账款周转率 = 营业成本 / 平均应付账款\n3. 应付账款周转天数 = 360 / 应付账款周转率\n"
        "经济含义：衡量企业支付供应商款项的平均天数\n"
        "符号处理/解读：天数越长说明企业占用供应商资金能力越强，但过长可能影响供应链关系\n"
        "缺失处理：营业成本或应付账款数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业应付账款管理能力和供应链议价能力"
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
            "operating_cost" not in income.columns
            or "accounts_payable" not in balance.columns
        ):
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        ap = balance["accounts_payable"].astype(float)

        common_idx = cost.index.intersection(ap.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        ap = ap.loc[common_idx]

        avg_ap = (ap + ap.shift(1)) / 2
        turnover = safe_divide(cost, avg_ap)
        result = safe_divide(360, turnover)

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
        cost = ctx.fin("operating_cost")
        ap = ctx.fin("accounts_payable")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n_periods

        ap_lag1 = group_shift_n_periods(ap, gl, ng, ctx.report_months, 1).to_numpy(dtype=float)
        avg_ap = np.where(np.isnan(ap_lag1), ap, (ap + ap_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            turnover = np.where(np.abs(avg_ap) > 1e-12, cost / avg_ap, np.nan)
            result = np.where(np.abs(turnover) > 1e-12, 360 / turnover, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register("capital_reserve_fund_per_share", aliases=["每股资本公积金"])
class CapitalReserveFundPerShareFactor(FactorBase):
    name = "capital_reserve_fund_per_share"
    category = "financial"
    description = "每股资本公积金 = 资本公积金 / 总股本"
    detail = (
        "数据来源：资产负债表 (balance: capital_reserve/capital_reserve_fund/资本公积金/资本公积)、利润表或资产负债表 (total_shares)\n"
        "构造/计算方法：\n1. 每股资本公积金 = 资本公积金 / 总股本\n"
        "经济含义：每股资本公积金，反映股本溢价、接受捐赠等形成的资本积累\n"
        "符号处理/解读：值越高资本公积越充裕，企业转增股本潜力越大\n"
        "缺失处理：资本公积金或总股本数据缺失时返回空序列\n"
        "使用场景/局限：用于评估企业股本扩张（转增股本）潜力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )

        if balance.empty:
            return pd.Series(dtype=float)

        capital_reserve = _get_col(
            balance,
            ["capital_reserve", "capital_reserve_fund", "资本公积金", "资本公积"],
        )
        if capital_reserve is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = capital_reserve.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(
            capital_reserve.loc[common_idx], total_shares.loc[common_idx]
        )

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
        capital_reserve = ctx.fin("capital_reserve")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, capital_reserve / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register(
    "cash_and_equivalents_per_share", aliases=["每股现金及现金等价物余额"]
)
class CashAndEquivalentsPerShareFactor(FactorBase):
    name = "cash_and_equivalents_per_share"
    category = "financial"
    description = "每股现金及现金等价物余额 = 期末现金及现金等价物余额 / 总股本"
    detail = (
        "数据来源：资产负债表 (balance: cash_equivalents/cash_and_equivalents/货币资金)\n"
        "构造/计算方法：\n1. 每股现金及现金等价物 = 期末现金及现金等价物余额 / 总股本\n2. 优先取cash_equivalents字段，回退到货币资金\n"
        "经济含义：每股持有的现金及现金等价物\n"
        "符号处理/解读：值越高每股现金储备越充足，安全边际越大\n"
        "缺失处理：数据缺失时返回空序列\n"
        "使用场景/局限：用于评估企业现金充裕度和短期偿债能力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )

        if balance.empty:
            return pd.Series(dtype=float)

        cash = _get_col(
            balance,
            ["cash_equivalents", "cash_and_equivalents", "期末现金及现金等价物余额"],
        )
        if cash is None:
            cash = _get_col(balance, ["cash_equivalents", "monetary_fund", "货币资金"])
        if cash is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = cash.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(cash.loc[common_idx], total_shares.loc[common_idx])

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
        cash = ctx.fin("cash_equivalents")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(total_shares) > 1e-12, cash / total_shares, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register("cash_flow_to_price_ratio", aliases=["现金流市值比"])
class CashFlowToPriceRatioFactor(FactorBase):
    name = "cash_flow_to_price_ratio"
    category = "financial"
    description = "现金流市值比 = 1 / pcf_ratio(ttm)"
    detail = (
        "数据来源：估值表 (valuation: pcf_ratio)\n"
        "构造/计算方法：\n1. 现金流市值比 = 1 / 市现率(PCF, TTM)\n2. 即 现金流市值比 = 经营活动现金流(TTM) / 总市值\n"
        "经济含义：单位市值对应的现金流，即现金流收益率（earnings yield的现金流版本）\n"
        "符号处理/解读：值越高说明现金流相对市价越充裕，估值越有吸引力\n"
        "缺失处理：PCF数据缺失时返回空序列\n"
        "使用场景/局限：用于现金流角度估值，比PE更难被操纵，但PCF数据可得性可能有限"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        valuation = self.data_source.get_valuation(symbol, end_date=end_date)
        if valuation.empty:
            return pd.Series(dtype=float)

        if "pcf_ratio" not in valuation.columns:
            return pd.Series(dtype=float)

        pcf = valuation["pcf_ratio"].astype(float)
        series = safe_divide(1.0, pcf)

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
            include_valuation=True,
            **kwargs,
        )
        pcf = ctx.val("pcf_ratio")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(pcf) > 1e-12, 1.0 / pcf, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register("cashflow_per_share_ttm", aliases=["每股现金流量净额"])
class CashflowPerShareTTMFactor(FactorBase):
    name = "cashflow_per_share_ttm"
    category = "financial"
    description = "每股现金流量净额 = 现金流量净额(TTM) / 总股本"
    detail = (
        "数据来源：现金流量表 (cashflow: net_increase_cash/operating_cash_flow)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. TTM现金流量净额 = Σ(最近4个季度现金流量净额)\n2. 每股现金流量净额 = TTM现金流量净额 / 总股本\n3. 优先取净增加额(net_increase_cash)，回退到经营活动现金流(operating_cash_flow)\n"
        "经济含义：每股现金流量净额（TTM），衡量每股的现金创造能力\n"
        "符号处理/解读：正值表示每股现金净流入\n"
        "缺失处理：现金流或总股本数据缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估现金流水平，结合经营现金流更准确"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if cashflow.empty:
            return pd.Series(dtype=float)

        net_cashflow = _get_col(
            cashflow, ["net_increase_cash", "现金及现金等价物净增加额", "现金流量净额"]
        )
        if net_cashflow is None:
            net_cashflow = _get_col(
                cashflow,
                [
                    "operating_cash_flow",
                    "net_operate_cash_flow",
                    "经营活动产生的现金流量净额",
                    "经营活动现金流量净额",
                ],
            )
        if net_cashflow is None:
            return pd.Series(dtype=float)

        net_cashflow_ttm = _ttm(net_cashflow)
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = net_cashflow_ttm.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(
            net_cashflow_ttm.loc[common_idx], total_shares.loc[common_idx]
        )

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
        net_cashflow = ctx.fin_ttm("net_increase_cash")
        if np.all(np.isnan(net_cashflow)):
            net_cashflow = ctx.fin_ttm("operating_cash_flow")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, net_cashflow / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register("financial_assets", aliases=["金融资产"])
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
    "inventory_turnover",
    aliases=["inventory_turnover", "存货周转率"],
)
class InventoryTurnoverFactor(FactorBase):
    name = "inventory_turnover"
    category = "financial"
    description = "存货周转率 = 营业成本 / 平均存货(两期简单平均)"
    detail = (
        "数据来源：利润表 (income: operating_cost)、资产负债表 (balance: inventory)\n"
        "构造/计算方法：\n1. 平均存货 = (本期存货 + 上期存货) / 2\n2. 存货周转率 = 营业成本 / 平均存货\n"
        "经济含义：存货周转率，衡量企业存货管理效率\n"
        "符号处理/解读：值越高存货周转越快，意味着存货变现能力强；过高可能暗示缺货风险\n"
        "缺失处理：营业成本或存货数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业存货管理效率，不同行业差异大（如零售业高周转）"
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

        if "operating_cost" not in income.columns or "inventory" not in balance.columns:
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        inventory = balance["inventory"].astype(float)

        common_idx = cost.index.intersection(inventory.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        inventory = inventory.loc[common_idx]

        avg_inventory = (inventory + inventory.shift(1)) / 2
        result = safe_divide(cost, avg_inventory)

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
        cost = ctx.fin("operating_cost")
        inventory = ctx.fin("inventory")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n_periods

        inv_lag1 = group_shift_n_periods(inventory, gl, ng, ctx.report_months, 1).to_numpy(dtype=float)
        avg_inv = np.where(np.isnan(inv_lag1), inventory, (inventory + inv_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_inv) > 1e-12, cost / avg_inv, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register(
    "inventory_turnover_days_q",
    aliases=["inventory_turnover_days_q", "存货周转天数"],
)
class InventoryTurnoverDaysFactor(FactorBase):
    name = "inventory_turnover_days_q"
    category = "financial"
    description = "存货周转天数(单季) = 365 / 存货周转率"
    detail = (
        "数据来源：利润表 (income: operating_cost)、资产负债表 (balance: inventory)\n"
        "构造/计算方法：\n1. 平均存货 = (本期存货 + 上期存货) / 2\n2. 存货周转率 = 营业成本 / 平均存货\n3. 存货周转天数 = 365 / 存货周转率\n"
        "经济含义：存货周转天数，衡量存货从入库到销售的平均天数\n"
        "符号处理/解读：天数越短存货周转越快；不同行业差异显著\n"
        "缺失处理：营业成本或存货数据缺失时返回空序列\n"
        "使用场景/局限：用于分析存货变现速度和资金占用效率"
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

        if "operating_cost" not in income.columns or "inventory" not in balance.columns:
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        inventory = balance["inventory"].astype(float)

        common_idx = cost.index.intersection(inventory.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        inventory = inventory.loc[common_idx]

        avg_inventory = (inventory + inventory.shift(1)) / 2
        turnover = safe_divide(cost, avg_inventory)
        result = safe_divide(365, turnover)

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
        cost = ctx.fin("operating_cost")
        inventory = ctx.fin("inventory")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n_periods

        inv_lag1 = group_shift_n_periods(inventory, gl, ng, ctx.report_months, 1).to_numpy(dtype=float)
        avg_inv = np.where(np.isnan(inv_lag1), inventory, (inventory + inv_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            turnover = np.where(np.abs(avg_inv) > 1e-12, cost / avg_inv, np.nan)
            result = np.where(np.abs(turnover) > 1e-12, 365 / turnover, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register(
    "net_operate_cash_flow_per_share",
    aliases=["net_operate_cash_flow_per_share", "每股经营现金流"],
)
class NetOperateCashFlowPerShareFactor(FactorBase):
    name = "net_operate_cash_flow_per_share"
    category = "financial"
    description = "每股经营活动净现金流 = 经营活动产生的现金流量净额 / 总股本"
    detail = (
        "数据来源：现金流量表 (cashflow: operating_cash_flow)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股经营活动净现金流 = 经营活动现金流量净额 / 总股本\n"
        "经济含义：每股经营活动净现金流，衡量每股的现金创造能力\n"
        "符号处理/解读：正值表示每股经营现金流为正，持续正值说明造血能力强\n"
        "缺失处理：经营现金流或总股本缺失时返回空序列\n"
        "使用场景/局限：用于评估每股现金流质量，是利润质量的验证指标"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_df = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        ocf = None
        cashflow_df = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        if not cashflow_df.empty:
            ocf = _get_col(
                cashflow_df,
                [
                    "经营活动产生的现金流量净额",
                    "net_operate_cash_flow",
                    "经营活动现金流量净额",
                    "operating_cash_flow",
                    "operating_cf",
                ],
            )

        if ocf is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income_df, balance_df)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = ocf.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(ocf.loc[common_idx], total_shares.loc[common_idx])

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
        ocf = ctx.fin("operating_cash_flow")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                ocf / total_shares,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register("net_working_capital", aliases=["净运营资本"])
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

@FactorRegistry.register("operating_assets", aliases=["经营性资产"])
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

@FactorRegistry.register(
    "operating_cycle",
    aliases=["营业周期"],
)
class OperatingCycleFactor(FactorBase):
    name = "operating_cycle"
    category = "financial"
    description = "营业周期 = 存货周转天数 + 应收账款周转天数"
    detail = (
        "数据来源：利润表 (income: operating_cost, revenue)、资产负债表 (balance: inventory, accounts_receivable)\n"
        "构造/计算方法：\n1. 存货周转率 = 营业成本 / 平均存货\n2. 存货周转天数 = 365 / 存货周转率\n3. 应收账款周转率 = 营业收入 / 平均应收账款\n4. 应收账款周转天数 = 365 / 应收账款周转率\n5. 营业周期 = 存货周转天数 + 应收账款周转天数\n"
        "经济含义：营业周期，企业从采购存货到销售回款的平均天数\n"
        "符号处理/解读：天数越短资金周转越快，营运效率越高；天数越长资金占用越久\n"
        "缺失处理：营业成本、存货或应收账款数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业营运资金管理效率，不同行业差异大"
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

        required_income = {"operating_cost"}
        required_balance = {"inventory", "accounts_receivable"}
        if not required_income.issubset(set(income.columns)):
            return pd.Series(dtype=float)
        if not required_balance.issubset(set(balance.columns)):
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        inventory = balance["inventory"].astype(float)
        ar = balance["accounts_receivable"].astype(float)

        common_idx = cost.index.intersection(inventory.index).intersection(ar.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        revenue = revenue.loc[common_idx]
        inventory = inventory.loc[common_idx]
        ar = ar.loc[common_idx]

        avg_inventory = (inventory + inventory.shift(1)) / 2
        avg_ar = (ar + ar.shift(1)) / 2

        inv_turnover = safe_divide(cost, avg_inventory)
        ar_turnover = safe_divide(revenue, avg_ar)

        inv_days = safe_divide(365, inv_turnover)
        ar_days = safe_divide(365, ar_turnover)

        result = inv_days + ar_days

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
        cost = ctx.fin("operating_cost")
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        inventory = ctx.fin("inventory")
        ar = ctx.fin("accounts_receivable")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n_periods

        inv_lag1 = group_shift_n_periods(inventory, gl, ng, ctx.report_months, 1).to_numpy(dtype=float)
        ar_lag1 = group_shift_n_periods(ar, gl, ng, ctx.report_months, 1).to_numpy(dtype=float)
        avg_inv = np.where(np.isnan(inv_lag1), inventory, (inventory + inv_lag1) / 2)
        avg_ar = np.where(np.isnan(ar_lag1), ar, (ar + ar_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_turnover = np.where(np.abs(avg_inv) > 1e-12, cost / avg_inv, np.nan)
            ar_turnover = np.where(np.abs(avg_ar) > 1e-12, revenue / avg_ar, np.nan)
            inv_days = np.where(
                np.abs(inv_turnover) > 1e-12, 365 / inv_turnover, np.nan
            )
            ar_days = np.where(np.abs(ar_turnover) > 1e-12, 365 / ar_turnover, np.nan)
            result = inv_days + ar_days
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register("operating_profit_per_share", aliases=["每股营业利润"])
class OperatingProfitPerShareFactor(FactorBase):
    name = "operating_profit_per_share"
    category = "financial"
    description = "每股营业利润 = 营业利润 / 总股本"
    detail = (
        "数据来源：利润表 (income: operating_profit/营业利润)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股营业利润 = 营业利润 / 总股本\n"
        "经济含义：每股营业利润，衡量每股的主营业务盈利能力\n"
        "符号处理/解读：正值表示每股营业利润为正\n"
        "缺失处理：营业利润或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估主营业务盈利能力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = op_profit.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(op_profit.loc[common_idx], total_shares.loc[common_idx])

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
        op_profit = ctx.fin("operating_profit")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                op_profit / total_shares,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register("operating_profit_per_share_ttm", aliases=["每股营业利润TTM"])
class OperatingProfitPerShareTTMFactor(FactorBase):
    name = "operating_profit_per_share_ttm"
    category = "financial"
    description = "每股营业利润TTM = 营业利润(TTM) / 总股本"
    detail = (
        "数据来源：利润表 (income: operating_profit)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. TTM营业利润 = Σ(最近4个季度营业利润)\n2. 每股营业利润TTM = TTM营业利润 / 总股本\n"
        "经济含义：每股营业利润（TTM），滚动12个月每股主营业务盈利\n"
        "符号处理/解读：正值表示每股持续盈利\n"
        "缺失处理：营业利润或总股本缺失时返回空序列\n"
        "使用场景/局限：用滚动口径评估每股主营业务盈利能力，消除季节性"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            return pd.Series(dtype=float)

        op_profit_ttm = _ttm(op_profit)
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = op_profit_ttm.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(
            op_profit_ttm.loc[common_idx], total_shares.loc[common_idx]
        )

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
        op_profit_ttm = ctx.fin_ttm("operating_profit")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, op_profit_ttm / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register(
    "operating_revenue_per_share", aliases=["operating_revenue_per_share", "每股营收"]
)
class OperatingRevenuePerShareFactor(FactorBase):
    name = "operating_revenue_per_share"
    category = "financial"
    description = "每股营业收入 = 营业收入 / 总股本"
    detail = (
        "数据来源：利润表 (income: operating_revenue/total_revenue)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股营业收入 = 营业收入 / 总股本\n"
        "经济含义：每股营业收入\n"
        "符号处理/解读：值越高每股营收规模越大\n"
        "缺失处理：营收或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估营收规模"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_df = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income_df.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income_df, ["operating_revenue", "营业收入"])
        if revenue is None:
            revenue = _get_col(income_df, ["total_revenue", "营业总收入"])

        total_shares = _get_total_shares(income_df, balance_df)

        if revenue is None or total_shares is None:
            return pd.Series(dtype=float)

        common_idx = revenue.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(revenue.loc[common_idx], total_shares.loc[common_idx])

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
        revenue = ctx.fin("operating_revenue")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                np.where(
                    np.isnan(revenue),
                    ctx.fin("total_revenue") / total_shares,
                    revenue / total_shares,
                ),
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register("operating_revenue_per_share_ttm", aliases=["每股营业收入TTM"])
class OperatingRevenuePerShareTTMFactor(FactorBase):
    name = "operating_revenue_per_share_ttm"
    category = "financial"
    description = "每股营业收入TTM = 营业收入(TTM) / 总股本"
    detail = (
        "数据来源：利润表 (income: operating_revenue/total_revenue)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. TTM营业收入 = Σ(最近4个季度营业收入)\n2. 每股营业收入TTM = TTM营业收入 / 总股本\n"
        "经济含义：每股营业收入（TTM）\n"
        "符号处理/解读：值越高每股滚动营收规模越大\n"
        "缺失处理：营收或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估滚动营收规模"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            revenue = _get_col(income, ["total_revenue", "营业总收入"])
        if revenue is None:
            return pd.Series(dtype=float)

        revenue_ttm = _ttm(revenue)
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = revenue_ttm.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(revenue_ttm.loc[common_idx], total_shares.loc[common_idx])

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
        revenue_ttm = ctx.fin_ttm("operating_revenue")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                np.where(
                    np.isnan(revenue_ttm),
                    ctx.fin_ttm("total_revenue") / total_shares,
                    revenue_ttm / total_shares,
                ),
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register("surplus_reserve_fund_per_share", aliases=["每股盈余公积金"])
class SurplusReserveFundPerShareFactor(FactorBase):
    name = "surplus_reserve_fund_per_share"
    category = "financial"
    description = "每股盈余公积金 = 盈余公积金 / 总股本"
    detail = (
        "数据来源：资产负债表 (balance: surplus_reserve/surplus_reserve_fund/盈余公积金)、利润表/资产负债表 (total_shares)\n"
        "构造/计算方法：\n1. 每股盈余公积金 = 盈余公积金 / 总股本\n"
        "经济含义：每股盈余公积金，反映从税后利润中提取的积累资金\n"
        "符号处理/解读：值越高盈余积累越充裕\n"
        "缺失处理：盈余公积金或总股本缺失时返回空序列\n"
        "使用场景/局限：用于分析企业利润留存和资本积累情况"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )

        if balance.empty:
            return pd.Series(dtype=float)

        surplus = _get_col(
            balance, ["surplus_reserve", "surplus_reserve_fund", "盈余公积金"]
        )
        if surplus is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = surplus.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(surplus.loc[common_idx], total_shares.loc[common_idx])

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
        surplus = ctx.fin("surplus_reserve")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                surplus / total_shares,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register(
    "total_asset_turnover",
    aliases=["total_asset_turnover", "总资产周转率"],
)
class TotalAssetTurnoverFactor(FactorBase):
    name = "total_asset_turnover"
    category = "financial"
    description = "总资产周转率 = 营业收入 / 平均总资产"
    detail = (
        "数据来源：利润表 (income: operating_revenue/total_revenue)、资产负债表 (balance: total_assets)\n"
        "构造/计算方法：\n1. 平均总资产 = (本期总资产 + 上期总资产) / 2\n2. 总资产周转率 = 营业收入 / 平均总资产\n"
        "经济含义：总资产周转率，衡量企业每元资产产生收入的能力\n"
        "符号处理/解读：值越高资产运营效率越高；不同行业差异显著\n"
        "缺失处理：营收或总资产数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业整体运营效率，杜邦分析组成部分"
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

        revenue = _get_revenue(income)
        if revenue is None or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        assets = balance["total_assets"].astype(float)

        common_idx = revenue.index.intersection(assets.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        assets = assets.loc[common_idx]

        avg_assets = (assets + assets.shift(1)) / 2
        result = safe_divide(revenue, avg_assets)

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
        revenue = ctx.fin("operating_revenue")
        total_assets = ctx.fin("total_assets")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n_periods

        assets_lag1 = group_shift_n_periods(total_assets, gl, ng, ctx.report_months, 1).to_numpy(dtype=float)
        avg_assets = np.where(
            np.isnan(assets_lag1), total_assets, (total_assets + assets_lag1) / 2
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_assets) > 1e-12, revenue / avg_assets, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register(
    "total_operating_cost_per_share",
    aliases=["total_operating_cost_per_share", "每股营业总成本"],
)
class TotalOperatingCostPerShareFactor(FactorBase):
    name = "total_operating_cost_per_share"
    category = "financial"
    description = "每股营业总成本 = 营业总成本 / 总股本"
    detail = (
        "数据来源：利润表 (income: total_operating_cost/营业总成本，或 operating_cost+sale_expense+admin_expense+financial_expense 手动加总)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股营业总成本 = 营业总成本 / 总股本\n2. 若无总成本字段，则手动加总：营业总成本 = 营业成本 + 销售费用 + 管理费用 + 财务费用\n"
        "经济含义：每股营业总成本\n"
        "符号处理/解读：值越高每股成本负担越重\n"
        "缺失处理：成本数据或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估成本结构"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_df = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income_df.empty:
            return pd.Series(dtype=float)

        total_cost = _get_col(
            income_df,
            [
                "营业总成本",
                "total_operating_cost",
            ],
        )
        if total_cost is None:
            operating_cost = _get_col(income_df, ["operating_cost", "营业成本"])
            sale_expense = _get_col(income_df, ["sale_expense", "销售费用"])
            admin_expense = _get_col(income_df, ["admin_expense", "管理费用"])
            financial_expense = _get_col(income_df, ["financial_expense", "财务费用"])

            components = []
            if operating_cost is not None:
                components.append(operating_cost)
            if sale_expense is not None:
                components.append(sale_expense)
            if admin_expense is not None:
                components.append(admin_expense)
            if financial_expense is not None:
                components.append(financial_expense)

            if not components:
                return pd.Series(dtype=float)

            total_cost = pd.concat(components, axis=1).sum(axis=1)

        total_shares = _get_total_shares(income_df, balance_df)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = total_cost.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(total_cost.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series
