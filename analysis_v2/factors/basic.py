"""
基础类因子模块

实现从利润表和现金流量表提取的TTM因子：
- net_profit_ttm              净利润TTM
- operating_profit_ttm         营业利润TTM
- operating_revenue_ttm        营业收入TTM
- total_operating_cost_ttm     营业总成本TTM
- administration_expense_ttm   管理费用TTM
- financial_expense_ttm        财务费用TTM
- asset_impairment_loss_ttm    资产减值损失TTM
- goods_sale_and_service_render_cash_ttm  销售商品提供劳务收到的现金TTM
- net_operate_cash_flow_ttm    经营活动净现金流TTM
- ebit                         息税前利润
- ebitda                       息税折旧摊销前利润

数据通过 AbstractDataSource 抽象接口获取：
- get_financial(table="income")    → 利润表
- get_financial(table="cashflow")   → 现金流量表
"""

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide


def _normalize_income(df: pd.DataFrame) -> pd.DataFrame:
    """标准化利润表字段。"""
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()

    field_map = {
        "净利润": "net_profit",
        "归属于母公司股东的净利润": "net_profit_parent",
        "归母净利润": "net_profit_parent",
        "营业总收入": "total_revenue",
        "营业收入": "operating_revenue",
        "利润总额": "total_profit",
        "营业利润": "operating_profit",
        "营业成本": "operating_cost",
        "营业总成本": "total_operating_cost",
        "管理费用": "admin_expense",
        "财务费用": "financial_expense",
        "资产减值损失": "asset_impairment_loss",
        "利息支出": "interest_expense",
        "所得税费用": "income_tax_expense",
        "折旧": "depreciation",
        "无形资产摊销": "amortization",
        "长期待摊费用摊销": "long_term_deferred_expense",
        "固定资产折旧": "fixed_assets_depreciation",
    }

    for old, new in field_map.items():
        if old in df.columns and new not in df.columns:
            df[new] = pd.to_numeric(df[old], errors="coerce")

    df = df.sort_index()
    return df


def _normalize_cashflow(df: pd.DataFrame) -> pd.DataFrame:
    """标准化现金流量表字段。"""
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()

    field_map = {
        "销售商品、提供劳务收到的现金": "goods_sale_cash",
        "收到其他与经营活动有关的现金": "other_operating_cash",
        "经营活动现金流入小计": "operating_cash_inflow",
        "购买商品、接受劳务支付的现金": "goods_purchase_cash",
        "支付给职工以及为职工支付的现金": "employee_cash",
        "支付的各项税费": "tax_cash",
        "支付其他与经营活动有关的现金": "other_operating_cash_out",
        "经营活动现金流出小计": "operating_cash_outflow",
        "经营活动产生的现金流量净额": "operating_cash_flow",
        "吸收投资收到的现金": "investment_cash",
        "取得借款收到的现金": "loan_cash",
        "偿还债务支付的现金": "debt_repayment_cash",
        "分配股利、利润或偿付利息支付的现金": "dividend_interest_cash",
        "筹资活动现金流出小计": "financing_cash_outflow",
        "筹资活动产生的现金流量净额": "financing_cash_flow",
        "现金及现金等价物净增加额": "net_cash_change",
    }

    for old, new in field_map.items():
        if old in df.columns and new not in df.columns:
            df[new] = pd.to_numeric(df[old], errors="coerce")

    df = df.sort_index()
    return df


def _ttm(series: pd.Series, window: int = 4) -> pd.Series:
    """计算TTM值（最近4个季度求和）。"""
    if series.empty:
        return series
    return series.rolling(window=window, min_periods=window).sum()


def _get_ttm_value(
    income: pd.DataFrame,
    cashflow: pd.DataFrame,
    income_field: Optional[str] = None,
    cashflow_field: Optional[str] = None,
    end_date: Optional[str] = None,
    count: Optional[int] = None,
) -> pd.Series:
    """
    获取TTM值，优先从利润表获取，备选从现金流量表获取。

    Args:
        income: 利润表数据
        cashflow: 现金流量表数据
        income_field: 利润表字段名
        cashflow_field: 现金流量表字段名
        end_date: 结束日期
        count: 返回数量

    Returns:
        TTM值序列
    """
    series = pd.Series(dtype=float)

    if income_field and income_field in income.columns:
        series = income[income_field].astype(float)
    elif cashflow_field and cashflow_field in cashflow.columns:
        series = cashflow[cashflow_field].astype(float)

    if series.empty:
        return pd.Series(dtype=float)

    ttm_series = _ttm(series)

    if end_date:
        ttm_series = ttm_series[ttm_series.index <= pd.Timestamp(end_date)]

    if count is not None and count > 0:
        ttm_series = ttm_series.tail(count)

    return ttm_series


@FactorRegistry.register(
    "net_profit_ttm",
    aliases=["net_profit_ttm", "净利润TTM"],
)
class NetProfitTTMFactor(FactorBase):
    name = "net_profit_ttm"
    category = "fundamentals"
    description = "净利润TTM = 最近4个季度净利润之和"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty or "net_profit" not in income.columns:
            return pd.Series(dtype=float)

        net_profit = income["net_profit"].astype(float)
        result = _ttm(net_profit)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register(
    "operating_profit_ttm",
    aliases=["operating_profit_ttm", "营业利润TTM"],
)
class OperatingProfitTTMFactor(FactorBase):
    name = "operating_profit_ttm"
    category = "fundamentals"
    description = "营业利润TTM = 最近4个季度营业利润之和"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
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


@FactorRegistry.register(
    "operating_revenue_ttm",
    aliases=["operating_revenue_ttm", "营业收入TTM"],
)
class OperatingRevenueTTMFactor(FactorBase):
    name = "operating_revenue_ttm"
    category = "fundamentals"
    description = "营业收入TTM = 最近4个季度营业收入之和"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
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


@FactorRegistry.register(
    "total_operating_cost_ttm",
    aliases=["total_operating_cost_ttm", "营业总成本TTM"],
)
class TotalOperatingCostTTMFactor(FactorBase):
    name = "total_operating_cost_ttm"
    category = "fundamentals"
    description = "营业总成本TTM = 最近4个季度营业总成本之和"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty or "total_operating_cost" not in income.columns:
            return pd.Series(dtype=float)

        cost = income["total_operating_cost"].astype(float)
        result = _ttm(cost)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register(
    "administration_expense_ttm",
    aliases=["administration_expense_ttm", "管理费用TTM"],
)
class AdministrationExpenseTTMFactor(FactorBase):
    name = "administration_expense_ttm"
    category = "fundamentals"
    description = "管理费用TTM = 最近4个季度管理费用之和"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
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


@FactorRegistry.register(
    "financial_expense_ttm",
    aliases=["financial_expense_ttm", "财务费用TTM"],
)
class FinancialExpenseTTMFactor(FactorBase):
    name = "financial_expense_ttm"
    category = "fundamentals"
    description = "财务费用TTM = 最近4个季度财务费用之和"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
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


@FactorRegistry.register(
    "asset_impairment_loss_ttm",
    aliases=["asset_impairment_loss_ttm", "资产减值损失TTM"],
)
class AssetImpairmentLossTTMFactor(FactorBase):
    name = "asset_impairment_loss_ttm"
    category = "fundamentals"
    description = "资产减值损失TTM = 最近4个季度资产减值损失之和"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty or "asset_impairment_loss" not in income.columns:
            return pd.Series(dtype=float)

        loss = income["asset_impairment_loss"].astype(float)
        result = _ttm(loss)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register(
    "goods_sale_and_service_render_cash_ttm",
    aliases=["goods_sale_and_service_render_cash_ttm", "销售商品提供劳务收到的现金TTM"],
)
class GoodsSaleCashTTMFactor(FactorBase):
    name = "goods_sale_and_service_render_cash_ttm"
    category = "fundamentals"
    description = "销售商品提供劳务收到的现金TTM = 最近4个季度销售商品提供劳务收到的现金之和"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        cashflow = _normalize_cashflow(cashflow_raw)

        if cashflow.empty or "goods_sale_cash" not in cashflow.columns:
            return pd.Series(dtype=float)

        cash = cashflow["goods_sale_cash"].astype(float)
        result = _ttm(cash)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register(
    "net_operate_cash_flow_ttm",
    aliases=["net_operate_cash_flow_ttm", "经营活动净现金流TTM"],
)
class NetOperateCashFlowTTMFactor(FactorBase):
    name = "net_operate_cash_flow_ttm"
    category = "fundamentals"
    description = "经营活动净现金流TTM = 最近4个季度经营活动净现金流之和"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        cashflow = _normalize_cashflow(cashflow_raw)

        if cashflow.empty or "operating_cash_flow" not in cashflow.columns:
            return pd.Series(dtype=float)

        cash_flow = cashflow["operating_cash_flow"].astype(float)
        result = _ttm(cash_flow)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register(
    "ebit",
    aliases=["ebit", "EBIT", "息税前利润"],
)
class EBITFactor(FactorBase):
    name = "ebit"
    category = "fundamentals"
    description = "息税前利润 = 净利润 + 所得税费用 + 利息支出"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        if "net_profit" not in income.columns:
            return pd.Series(dtype=float)

        net_profit = income["net_profit"].astype(float)

        tax = income["income_tax_expense"].astype(float) if "income_tax_expense" in income.columns else 0
        interest = income["interest_expense"].astype(float) if "interest_expense" in income.columns else 0

        result = net_profit + tax + interest

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register(
    "ebitda",
    aliases=["ebitda", "EBITDA", "息税折旧摊销前利润"],
)
class EBITDAFactor(FactorBase):
    name = "ebitda"
    category = "fundamentals"
    description = "息税折旧摊销前利润 = 息税前利润(EBIT) + 折旧 + 摊销"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        if "net_profit" not in income.columns:
            return pd.Series(dtype=float)

        net_profit = income["net_profit"].astype(float)
        tax = income["income_tax_expense"].astype(float) if "income_tax_expense" in income.columns else 0
        interest = income["interest_expense"].astype(float) if "interest_expense" in income.columns else 0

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


__all__ = [
    "NetProfitTTMFactor",
    "OperatingProfitTTMFactor",
    "OperatingRevenueTTMFactor",
    "TotalOperatingCostTTMFactor",
    "AdministrationExpenseTTMFactor",
    "FinancialExpenseTTMFactor",
    "AssetImpairmentLossTTMFactor",
    "GoodsSaleCashTTMFactor",
    "NetOperateCashFlowTTMFactor",
    "EBITFactor",
    "EBITDAFactor",
]
