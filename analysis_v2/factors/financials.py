"""
基础财务因子模块
"""
from __future__ import annotations

from typing import Optional
import logging
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide, calc_ttm

logger = logging.getLogger(__name__)


def _ttm(series: pd.Series) -> pd.Series:
    """计算TTM值（使用核心工具类的去累计逻辑）。"""
    return calc_ttm(series)


def _get_col(df: pd.DataFrame, candidates: list[str]) -> Optional[pd.Series]:
    """从 DataFrame 中按候选列名查找并返回 Series。"""
    if df is None or df.empty: return None
    for col in candidates:
        if col in df.columns:
            return df[col].astype(float)
    return None

def _get_revenue(income: pd.DataFrame) -> Optional[pd.Series]:
    """获取营业收入，优先 operating_revenue，回退 total_revenue。"""
    return _get_col(income, ["operating_revenue", "total_revenue", "营业收入", "营业总收入"])

_FIN_INCOME_EN_COLS = {
    "total_revenue", "operating_revenue", "operating_profit", "net_profit",
    "total_profit", "operating_cost", "sale_expense", "admin_expense",
    "financial_expense", "interest_expense", "asset_impairment_loss",
    "income_tax_expense", "eps", "adjusted_net_profit",
    "net_profit_parent", "interest_income",
    "non_operating_income", "non_operating_expense", "diluted_eps",
    "fair_value_change_income", "invest_income", "operate_net_income",
    "total_shares", "net_interest_expense",
}

_FIN_BALANCE_EN_COLS = {
    "total_assets", "total_liabilities", "total_equity",
    "current_assets", "current_liabilities", "inventory",
    "accounts_receivable", "accounts_payable",
    "long_term_debt", "fixed_assets", "cash_equivalents",
    "notes_payable", "notes_receivable", "advance_receipts",
    "contract_liability", "non_current_liabilities",
    "non_current_assets", "prepayments", "bonds_payable",
    "equity_parent", "capital_reserve", "surplus_reserve",
    "undistributed_profit", "total_shares",
    "short_term_loan", "construction_in_progress", "intangible_assets",
    "other_equity_instruments",
}

def _normalize_income(df: pd.DataFrame) -> pd.DataFrame:
    """标准化利润表字段。"""
    if df is None or df.empty: return pd.DataFrame()
    df = df.copy()
    field_map = {
        "净利润": "net_profit", "归属于母公司股东的净利润": "net_profit_parent",
        "归母净利润": "net_profit_parent", "营业总收入": "total_revenue",
        "营业收入": "operating_revenue", "利润总额": "total_profit",
        "营业利润": "operating_profit", "营业成本": "operating_cost",
        "销售费用": "sale_expense", "管理费用": "admin_expense",
        "财务费用": "financial_expense", "资产减值损失": "asset_impairment_loss",
        "所得税费用": "income_tax_expense", "利息支出": "interest_expense",
        "每股收益": "eps",         "扣除非经常性损益后的净利润": "adjusted_net_profit",
        "营业外收入": "non_operating_income", "营业外支出": "non_operating_expense",
        "利息净支出": "net_interest_expense",
    }
    for old, new in field_map.items():
        if old in df.columns:
            mapped = pd.to_numeric(df[old], errors="coerce")
            if new in df.columns:
                df[new] = df[new].fillna(mapped)  # prefer English data, fill gaps from Chinese
            else:
                df[new] = mapped
    for col in _FIN_INCOME_EN_COLS:
        if col in df.columns and col not in df.columns.intersection(set(field_map.values())):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # Fill NaN for expense fields (they're often 0, not truly missing)
    for col in ["interest_expense", "income_tax_expense", "sale_expense", "admin_expense",
                 "financial_expense", "non_operating_income", "non_operating_expense",
                 "asset_impairment_loss", "fair_value_change_income"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    return df.sort_index()

def _normalize_balance(df: pd.DataFrame) -> pd.DataFrame:
    """标准化资产负债表字段。"""
    if df is None or df.empty: return pd.DataFrame()
    df = df.copy()
    field_map = {
        "资产总计": "total_assets", "负债合计": "total_liabilities",
        "股东权益": "total_equity", "股东权益合计": "total_equity", "所有者权益合计": "total_equity",
        "归属于母公司股东权益合计": "equity_parent", "归属于母公司股东的权益": "equity_parent", "流动资产合计": "current_assets",
        "流动资产": "current_assets", "流动负债合计": "current_liabilities",
        "流动负债": "current_liabilities", "存货": "inventory",
        "应收账款": "accounts_receivable", "应付账款": "accounts_payable",
        "应收票据": "notes_receivable", "应付票据": "notes_payable",
        "预收账款": "advance_receipts", "合同负债": "contract_liability",
        "非流动负债合计": "non_current_liabilities", "非流动负债": "non_current_liabilities",
        "非流动资产合计": "non_current_assets", "预付账款": "prepayments",
        "长期借款": "long_term_debt", "应付债券": "bonds_payable",
        "货币资金": "cash_equivalents", "固定资产": "fixed_assets",
        "总股本": "total_shares",
        "资本公积金": "capital_reserve", "盈余公积金": "surplus_reserve",
        "未分配利润": "undistributed_profit", "应付职工薪酬": "employee_payable",
        "应交税费": "tax_payable",
    }
    for old, new in field_map.items():
        if old in df.columns:
            mapped = pd.to_numeric(df[old], errors="coerce")
            if new in df.columns:
                df[new] = df[new].fillna(mapped)
            else:
                df[new] = mapped
    for col in _FIN_BALANCE_EN_COLS:
        if col in df.columns and col not in df.columns.intersection(set(field_map.values())):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_index()

_FIN_CASHFLOW_MAP = {
    "operating_cf": "operating_cash_flow",
    "investing_cf": "invest_cash_flow",
    "financing_cf": "financing_cash_flow",
    "net_increase_cash": "net_increase_cash",
    "goods_service_cash": "goods_sale_cash",
    "employee_cash": "employee_cash",
    "tax_cash": "tax_cash",
}
_FIN_CASHFLOW_EN_COLS = set(_FIN_CASHFLOW_MAP.keys())

def _normalize_cashflow(df: pd.DataFrame) -> pd.DataFrame:
    """标准化现金流量表字段。"""
    if df is None or df.empty: return pd.DataFrame()
    df = df.copy()
    field_map = {
        "经营活动产生的现金流量净额": "operating_cash_flow",
        "销售商品、提供劳务收到的现金": "goods_sale_cash",
        "支付给职工以及为职工支付的现金": "employee_cash",
        "支付的各项税费": "tax_cash",
        "投资活动产生的现金流量净额": "invest_cash_flow",
        "筹资活动产生的现金流量净额": "financing_cash_flow",
        "现金及现金等价物净增加额": "net_increase_cash",
    }
    for old, new in field_map.items():
        if old in df.columns: df[new] = pd.to_numeric(df[old], errors="coerce")
    for en_col, norm_col in _FIN_CASHFLOW_MAP.items():
        if en_col in df.columns and norm_col not in df.columns:
            df[norm_col] = pd.to_numeric(df[en_col], errors="coerce")
    return df.sort_index()

def _get_total_shares(income: pd.DataFrame, balance: pd.DataFrame) -> Optional[pd.Series]:
    """Get total shares from income or balance sheet."""
    col = _get_col(income, ["total_shares", "总股本", "期末总股本"])
    if col is not None and col.notna().any():
        return col
    col = _get_col(balance, ["total_shares", "总股本", "期末总股本"])
    if col is not None and col.notna().any():
        return col
    return None

def _calc_yoy_growth(series: pd.Series) -> pd.Series:
    """Calculate year-over-year growth rate for quarterly data."""
    if series is None or series.empty:
        return pd.Series(dtype=float)
    return safe_divide(series - series.shift(4), series.shift(4).abs())


@FactorRegistry.register("OperateNetIncome", aliases=["经营活动净收益"])
class OperateNetIncomeFactor(FactorBase):
    name = "OperateNetIncome"
    category = "financial"
    description = "经营活动净收益"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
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

@FactorRegistry.register("PEG", aliases=["市盈率相对盈利增长比率"])
class PEGFactor(FactorBase):
    name = "PEG"
    category = "financial"
    description = "市盈率相对盈利增长比率 = PE / (归母公司净利润TTM增长率 * 100)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        valuation = self.data_source.get_valuation(symbol, end_date=end_date)
        if valuation.empty or "pe_ratio" not in valuation.columns:
            return pd.Series(dtype=float)

        pe = valuation["pe_ratio"].astype(float)

        np_parent_ttm_factor = FactorRegistry.get("np_parent_company_owners_ttm")
        if np_parent_ttm_factor is None:
            return pd.Series(dtype=float)

        np_parent_ttm = np_parent_ttm_factor.compute(symbol, end_date=end_date, **kwargs)
        if np_parent_ttm.empty:
            return pd.Series(dtype=float)

        np_growth = safe_divide(np_parent_ttm, np_parent_ttm.shift(4)) - 1

        common_idx = pe.index.intersection(np_growth.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        pe_aligned = pe.loc[common_idx]
        growth_aligned = np_growth.loc[common_idx]

        series = pd.Series(dtype=float, index=common_idx)
        valid = (pe_aligned > 0) & (growth_aligned > 0)
        series[valid] = safe_divide(pe_aligned[valid], growth_aligned[valid] * 100)
        invalid = ~valid
        if invalid.any():
            safe_growth = growth_aligned.replace(0, 0.001).abs()
            safe_growth = safe_growth.where(growth_aligned > 0, 0.001)
            series[invalid] = safe_divide(pe_aligned[invalid], safe_growth[invalid] * 100)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


# ============================================================================
# 每股因子扩展
# ============================================================================

@FactorRegistry.register(
    "account_receivable_turnover",
    aliases=["account_receivable_turnover", "应收账款周转率"],
)
class AccountReceivableTurnoverFactor(FactorBase):
    name = "account_receivable_turnover"
    category = "financial"
    description = "应收账款周转率 = 营业收入 / 平均应收账款"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")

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

@FactorRegistry.register(
    "accounts_payable_turnover_days",
    aliases=["accounts_payable_turnover_days", "应付账款周转天数"],
)
class AccountsPayableTurnoverDaysFactor(FactorBase):
    name = "accounts_payable_turnover_days"
    category = "financial"
    description = "应付账款周转天数 = 360 / (营业成本 / 平均应付账款)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        if "operating_cost" not in income.columns or "accounts_payable" not in balance.columns:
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

@FactorRegistry.register("adjusted_profit", aliases=["adjusted_profit", "扣非净利润"])
class AdjustedProfitFactor(FactorBase):
    name = "adjusted_profit"
    category = "financial"
    description = "扣非净利润（扣除非经常性损益后的净利润）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        adjusted = _get_col(income, [
            "adjusted_net_profit",
            "扣除非经常性损益后的净利润",
            "deducted_net_profit",
            "扣非净利润",
            "净利润(扣除非经常性损益)",
        ])

        if adjusted is None:
            logger.warning(
                "adjusted_profit: 扣非净利润数据缺失，返回NaN。symbol=%s", symbol
            )
            net_profit = _get_col(income, ["net_profit", "净利润"])
            if net_profit is None:
                return pd.Series(dtype=float)
            return pd.Series(np.nan, index=net_profit.index)

        if end_date:
            adjusted = adjusted[adjusted.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            adjusted = adjusted.tail(count)

        return adjusted

@FactorRegistry.register("adjusted_profit_per_share", aliases=["adjusted_profit_per_share", "每股扣非净利润"])
class AdjustedProfitPerShareFactor(FactorBase):
    name = "adjusted_profit_per_share"
    category = "financial"
    description = "每股扣非净利润 = 扣非净利润 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_df = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        if income_df.empty:
            return pd.Series(dtype=float)

        adjusted = _get_col(income_df, [
            "扣除非经常性损益后的净利润",
            "deducted_net_profit",
            "扣非净利润",
            "净利润(扣除非经常性损益)",
        ])
        if adjusted is None:
            adjusted = _get_col(income_df, ["net_profit", "净利润"])

        total_shares = _get_total_shares(income_df, balance_df)

        if adjusted is None or total_shares is None:
            return pd.Series(dtype=float)

        common_idx = adjusted.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(adjusted.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register(
    "administration_expense_ttm",
    aliases=["administration_expense_ttm", "管理费用TTM"],
)
class AdministrationExpenseTTMFactor(FactorBase):
    name = "administration_expense_ttm"
    category = "financial"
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
    "asset_impairment_loss_ttm",
    aliases=["asset_impairment_loss_ttm", "资产减值损失TTM"],
)
class AssetImpairmentLossTTMFactor(FactorBase):
    name = "asset_impairment_loss_ttm"
    category = "financial"
    description = "资产减值损失TTM = 最近4个季度资产减值损失之和"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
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

@FactorRegistry.register("capital_reserve_fund_per_share", aliases=["每股资本公积金"])
class CapitalReserveFundPerShareFactor(FactorBase):
    name = "capital_reserve_fund_per_share"
    category = "financial"
    description = "每股资本公积金 = 资本公积金 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")

        if balance.empty:
            return pd.Series(dtype=float)

        capital_reserve = _get_col(balance, ["capital_reserve", "capital_reserve_fund", "资本公积金", "资本公积"])
        if capital_reserve is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = capital_reserve.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(capital_reserve.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("cash_and_equivalents_per_share", aliases=["每股现金及现金等价物余额"])
class CashAndEquivalentsPerShareFactor(FactorBase):
    name = "cash_and_equivalents_per_share"
    category = "financial"
    description = "每股现金及现金等价物余额 = 期末现金及现金等价物余额 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")

        if balance.empty:
            return pd.Series(dtype=float)

        cash = _get_col(balance, ["cash_equivalents", "cash_and_equivalents", "期末现金及现金等价物余额"])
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

@FactorRegistry.register("cash_flow_to_price_ratio", aliases=["现金流市值比"])
class CashFlowToPriceRatioFactor(FactorBase):
    name = "cash_flow_to_price_ratio"
    category = "financial"
    description = "现金流市值比 = 1 / pcf_ratio(ttm)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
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

@FactorRegistry.register("cashflow_per_share_ttm", aliases=["每股现金流量净额"])
class CashflowPerShareTTMFactor(FactorBase):
    name = "cashflow_per_share_ttm"
    category = "financial"
    description = "每股现金流量净额 = 现金流量净额(TTM) / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        if cashflow.empty:
            return pd.Series(dtype=float)

        net_cashflow = _get_col(cashflow, ["net_increase_cash", "现金及现金等价物净增加额", "现金流量净额"])
        if net_cashflow is None:
            net_cashflow = _get_col(cashflow, [
                "operating_cash_flow",
                "net_operate_cash_flow",
                "经营活动产生的现金流量净额",
                "经营活动现金流量净额",
            ])
        if net_cashflow is None:
            return pd.Series(dtype=float)

        net_cashflow_ttm = _ttm(net_cashflow)
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = net_cashflow_ttm.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(net_cashflow_ttm.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register(
    "ebit",
    aliases=["ebit", "EBIT", "息税前利润"],
)
class EBITFactor(FactorBase):
    name = "ebit"
    category = "financial"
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
    category = "financial"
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

@FactorRegistry.register("eps", aliases=["EPS", "每股收益"])
class EPSFactor(FactorBase):
    name = "eps"
    category = "financial"
    description = "每股收益（净利润 / 总股本）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "eps" in indicators.columns:
            series = indicators["eps"].astype(float)
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        eps_col = _get_col(income, ["eps", "basic_eps", "每股收益"])
        if eps_col is not None:
            series = eps_col
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        net_profit = _get_col(income, ["net_profit", "净利润"])
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        total_shares = _get_total_shares(income, balance)

        if net_profit is None or total_shares is None:
            return pd.Series(dtype=float)

        series = safe_divide(net_profit, total_shares)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("eps_ttm", aliases=["每股收益TTM"])
class EPSTTMFactor(FactorBase):
    name = "eps_ttm"
    category = "financial"
    description = "每股收益TTM = 过去12个月归母净利润(TTM) / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        if income.empty:
            return pd.Series(dtype=float)

        np_parent = _get_col(income, ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润"])
        if np_parent is None:
            np_parent = _get_col(income, ["net_profit", "净利润"])
        if np_parent is None:
            return pd.Series(dtype=float)

        np_parent_ttm = _ttm(np_parent)
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = np_parent_ttm.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(np_parent_ttm.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("financial_assets", aliases=["金融资产"])
class FinancialAssetsFactor(FactorBase):
    name = "financial_assets"
    category = "financial"
    description = "金融资产 = 货币资金 + 交易性金融资产 + 应收票据 + 应收利息 + 应收股利 + 可供出售金融资产 + 持有至到期投资"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        components = []
        for candidates in [
            ["cash_equivalents", "MONETARYFUNDS", "monetary_fund", "货币资金"],
            ["trading_financial_assets", "TRADE_FINASSET", "交易性金融资产"],
            ["notes_receivable", "NOTE_RECE", "应收票据"],
            ["interest_receivable", "INTEREST_RECE", "应收利息"],
            ["dividends_receivable", "DIVIDEND_RECE", "应收股利"],
            ["available_for_sale_financial_assets", "AVAILABLE_SALE_FINASSET", "可供出售金融资产"],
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

@FactorRegistry.register(
    "financial_expense_ttm",
    aliases=["financial_expense_ttm", "财务费用TTM"],
)
class FinancialExpenseTTMFactor(FactorBase):
    name = "financial_expense_ttm"
    category = "financial"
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

@FactorRegistry.register("financial_liability", aliases=["金融负债"])
class FinancialLiabilityFactor(FactorBase):
    name = "financial_liability"
    category = "financial"
    description = "金融负债 = (流动负债合计-无息流动负债)+(长期借款+应付债券)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        current_liability = _get_col(balance, ["current_liabilities", "total_current_liabilities", "流动负债合计", "流动负债"])
        if current_liability is None:
            return pd.Series(dtype=float)

        ifcl_factor = FactorRegistry.get("interest_free_current_liability")
        if ifcl_factor is None:
            return pd.Series(dtype=float)

        ifcl = ifcl_factor.compute(symbol, end_date=None, **kwargs)

        long_term_loan = _get_col(balance, ["long_term_debt", "LONG_LOAN", "long_term_loan", "长期借款"])
        bonds_payable = _get_col(balance, ["bonds_payable", "BOND_PAYABLE", "应付债券"])

        interest_debt = current_liability.copy()
        if not ifcl.empty:
            common_idx1 = current_liability.index.intersection(ifcl.index)
            if len(common_idx1) > 0:
                interest_debt.loc[common_idx1] = current_liability.loc[common_idx1] - ifcl.loc[common_idx1]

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

@FactorRegistry.register("financing_cash_growth_rate", aliases=["筹资活动现金流量净额增长率"])
class FinancingCashGrowthRateFactor(FactorBase):
    name = "financing_cash_growth_rate"
    category = "financial"
    description = "筹资活动现金流量净额增长率 = 过去12个月筹资现金流量净额 / 4季度前的12个月筹资现金流量净额 - 1"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        fcf_ttm_factor = FactorRegistry.get("net_finance_cash_flow_ttm")
        if fcf_ttm_factor is None:
            return pd.Series(dtype=float)

        sub_kwargs = {k: v for k, v in kwargs.items() if k != "count"}
        fcf_ttm = fcf_ttm_factor.compute(symbol, end_date=None, **sub_kwargs)
        if fcf_ttm.empty:
            return pd.Series(dtype=float)

        series = safe_divide(fcf_ttm, fcf_ttm.shift(4)) - 1

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register(
    "goods_sale_and_service_render_cash_ttm",
    aliases=["goods_sale_and_service_render_cash_ttm", "销售商品提供劳务收到的现金TTM"],
)
class GoodsSaleCashTTMFactor(FactorBase):
    name = "goods_sale_and_service_render_cash_ttm"
    category = "financial"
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
    "gross_income_ratio",
    aliases=["毛利率"],
)
class GrossIncomeRatioFactor(FactorBase):
    name = "gross_income_ratio"
    category = "financial"
    description = "销售毛利率 = (营业收入 - 营业成本) / 营业收入"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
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

@FactorRegistry.register("gross_profit_margin_pct", aliases=["gross_profit_margin_pct", "毛利率%"])
class GrossProfitMarginPctFactor(FactorBase):
    name = "gross_profit_margin_pct"
    category = "financial"
    description = "销售毛利率%（(营业收入 - 营业成本) / 营业收入 * 100）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "gross_profit_margin" in indicators.columns:
            series = pd.to_numeric(indicators["gross_profit_margin"], errors="coerce") * 100
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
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

@FactorRegistry.register("gross_profit_ttm", aliases=["毛利TTM"])
class GrossProfitTTMFactor(FactorBase):
    name = "gross_profit_ttm"
    category = "financial"
    description = "毛利TTM = (营业收入 - 营业成本) 过去4季度求和"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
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

@FactorRegistry.register("inc_net_profit_yoy", aliases=["inc_net_profit_year_on_year", "净利润同比增长%"])
class IncNetProfitYOYFactor(FactorBase):
    name = "inc_net_profit_yoy"
    category = "financial"
    description = "净利润同比增长%（(本期净利润 - 去年同期净利润) / |去年同期净利润| * 100）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        if net_profit is None:
            return pd.Series(dtype=float)

        series = _calc_yoy_growth(net_profit) * 100

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("inc_op_profit_yoy", aliases=["inc_operation_profit_year_on_year", "营业利润同比增长%"])
class IncOpProfitYOYFactor(FactorBase):
    name = "inc_op_profit_yoy"
    category = "financial"
    description = "营业利润同比增长%"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            return pd.Series(dtype=float)

        series = _calc_yoy_growth(op_profit) * 100

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("inc_return", aliases=["inc_return", "ROE变化"])
class IncReturnFactor(FactorBase):
    name = "inc_return"
    category = "financial"
    description = "ROE变化（本期ROE - 去年同期ROE）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        roe_factor = FactorRegistry.get("roe_pct")
        if roe_factor is None:
            return pd.Series(dtype=float)

        count = kwargs.get("count")
        fetch_count = max(count or 8, 12) + 4
        roe = roe_factor.compute(symbol, end_date=None, count=fetch_count)
        if roe.empty:
            return pd.Series(dtype=float)

        series = roe - roe.shift(4)
        series = series.dropna()

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("inc_revenue_yoy", aliases=["inc_revenue_year_on_year", "营收同比增长%"])
class IncRevenueYOYFactor(FactorBase):
    name = "inc_revenue_yoy"
    category = "financial"
    description = "营业收入同比增长%（(本期营收 - 去年同期营收) / |去年同期营收| * 100）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            return pd.Series(dtype=float)

        series = _calc_yoy_growth(revenue) * 100

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("inc_total_revenue_yoy", aliases=["inc_total_revenue_year_on_year"])
class IncTotalRevenueYOYFactor(FactorBase):
    name = "inc_total_revenue_yoy"
    category = "financial"
    description = "营业总收入同比增长%"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        total_revenue = _get_col(income, ["total_revenue", "营业总收入"])
        if total_revenue is None:
            total_revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if total_revenue is None:
            return pd.Series(dtype=float)

        series = _calc_yoy_growth(total_revenue) * 100

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("interest_carry_current_liability", aliases=["带息流动负债"])
class InterestCarryCurrentLiabilityFactor(FactorBase):
    name = "interest_carry_current_liability"
    category = "financial"
    description = "带息流动负债 = 流动负债合计 - 无息流动负债"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        current_liability = _get_col(balance, ["current_liabilities", "total_current_liabilities", "流动负债合计", "流动负债"])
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

@FactorRegistry.register("interest_free_current_liability", aliases=["无息流动负债"])
class InterestFreeCurrentLiabilityFactor(FactorBase):
    name = "interest_free_current_liability"
    category = "financial"
    description = "无息流动负债 = 应付票据+应付账款+预收账款+应交税费+应付利息+其他应付款+其他流动负债"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        components = []
        for candidates in [
            ["notes_payable", "NOTE_PAYABLE", "应付票据"],
            ["accounts_payable", "ACCOUNTS_PAYABLE", "应付账款"],
            ["advance_receipts", "contract_liability", "CONTRACT_LIAB", "预收账款", "合同负债"],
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

@FactorRegistry.register(
    "inventory_turnover",
    aliases=["inventory_turnover", "存货周转率"],
)
class InventoryTurnoverFactor(FactorBase):
    name = "inventory_turnover"
    category = "financial"
    description = "存货周转率 = 营业成本 / 平均存货(两期简单平均)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")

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

@FactorRegistry.register(
    "inventory_turnover_days_q",
    aliases=["inventory_turnover_days_q", "存货周转天数"],
)
class InventoryTurnoverDaysFactor(FactorBase):
    name = "inventory_turnover_days_q"
    category = "financial"
    description = "存货周转天数(单季) = 365 / 存货周转率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")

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

@FactorRegistry.register("net_asset_growth_rate", aliases=["净资产增长率"])
class NetAssetGrowthRateFactor(FactorBase):
    name = "net_asset_growth_rate"
    category = "financial"
    description = "净资产增长率 = (当季股东权益 / 3季度前股东权益) - 1"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        total_equity = _get_col(balance, ["total_equity", "股东权益合计", "净资产"])
        if total_equity is None:
            return pd.Series(dtype=float)

        series = safe_divide(total_equity, total_equity.shift(3)) - 1

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("net_asset_per_share", aliases=["每股净资产_pershare"])
class NetAssetPerShareFactor(FactorBase):
    name = "net_asset_per_share"
    category = "financial"
    description = "每股净资产 = (归属母公司所有者权益合计 - 其他权益工具) / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")

        if balance.empty:
            return pd.Series(dtype=float)

        parent_equity = _get_col(balance, ["TOTAL_PARENT_EQUITY", "equity_parent", "total_parent_equity", "parent_company_owners_equity", "归属母公司所有者权益合计"])
        other_equity_instruments = _get_col(balance, ["other_equity_instruments", "其他权益工具"])

        if parent_equity is None:
            parent_equity = _get_col(balance, ["total_equity", "股东权益合计", "净资产"])
        if parent_equity is None:
            return pd.Series(dtype=float)

        nav = parent_equity.copy()
        if other_equity_instruments is not None:
            common_idx = nav.index.intersection(other_equity_instruments.index)
            if len(common_idx) > 0:
                nav.loc[common_idx] = nav.loc[common_idx] - other_equity_instruments.loc[common_idx]

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = nav.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(nav.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("net_assets_per_share", aliases=["net_assets", "每股净资产", "BPS"])
class NetAssetsPerShareFactor(FactorBase):
    name = "net_assets_per_share"
    category = "financial"
    description = "每股净资产（净资产 / 总股本）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        nav = _get_col(balance, ["net_assets_per_share", "每股净资产"])
        if nav is not None:
            if end_date:
                nav = nav[nav.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                nav = nav.tail(count)
            return nav

        total_equity = _get_col(balance, ["total_equity", "股东权益合计", "净资产"])
        total_shares = _get_col(balance, ["total_shares", "总股本", "期末总股本"])

        if total_equity is None or total_shares is None:
            return pd.Series(dtype=float)

        # Note: Assumes total_equity and total_shares are in consistent units.
        # If total_equity is in 亿元 and total_shares is in 亿股, the result is in 元/股.
        series = safe_divide(total_equity, total_shares)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("net_debt", aliases=["净债务"])
class NetDebtFactor(FactorBase):
    name = "net_debt"
    category = "financial"
    description = "净债务 = 总债务 - 期末现金及现金等价物余额"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        short_term_loan = _get_col(balance, ["short_term_loan", "短期借款"])
        long_term_loan = _get_col(balance, ["long_term_debt", "LONG_LOAN", "long_term_loan", "长期借款"])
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

        cash = _get_col(balance, ["cash_equivalents", "cash_and_equivalents", "monetary_fund", "货币资金"])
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

@FactorRegistry.register("net_finance_cash_flow_ttm", aliases=["筹资活动现金流量净额TTM"])
class NetFinanceCashFlowTTMFactor(FactorBase):
    name = "net_finance_cash_flow_ttm"
    category = "financial"
    description = "筹资活动现金流量净额TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        if cashflow.empty:
            return pd.Series(dtype=float)

        fcf = _get_col(cashflow, [
            "筹资活动产生的现金流量净额",
            "net_finance_cash_flow",
            "筹资活动现金流量净额",
            "financing_cash_flow",
        ])
        if fcf is None:
            return pd.Series(dtype=float)

        series = _ttm(fcf)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("short_term_predicted_earnings_growth", aliases=["短期预测盈利增长率", "short_term_eps_growth"])
class ShortTermPredictedEarningsGrowthFactor(FactorBase):
    name = "short_term_predicted_earnings_growth"
    category = "financial"
    description = "短期预测盈利增长率 = (当年预测EPS - 上年实际EPS) / |上年实际EPS|"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        af = self.data_source.get_analyst_forecast(symbol, end_date=end_date)
        if af is None or af.empty:
            return pd.Series(dtype=float)

        actual = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if actual.empty or "eps" not in actual.columns:
            return pd.Series(dtype=float)

        actual_eps = actual["eps"].dropna()
        if actual_eps.empty:
            return pd.Series(dtype=float)

        last_actual = actual_eps.iloc[-1] if not actual_eps.empty else np.nan
        if pd.isna(last_actual) or abs(last_actual) < 1e-10:
            return pd.Series(dtype=float)

        forecast = af.sort_index()
        forecast_cols = [c for c in forecast.columns if "eps" in c.lower() and "mean" in c.lower()]
        if not forecast_cols:
            # try first numeric column
            numeric_cols = forecast.select_dtypes(include="number").columns
            if len(numeric_cols) >= 2:
                forecast_cols = [numeric_cols[0]]
            else:
                return pd.Series(dtype=float)

        forecast_eps = forecast[forecast_cols[0]].dropna()
        if forecast_eps.empty:
            return pd.Series(dtype=float)

        forecast_val = forecast_eps.iloc[-1]
        growth = safe_divide(forecast_val - last_actual, abs(last_actual))
        idx = pd.DatetimeIndex([pd.Timestamp(end_date)]) if end_date else pd.DatetimeIndex([pd.Timestamp.now()])
        return pd.Series(growth, index=idx)


@FactorRegistry.register("long_term_predicted_earnings_growth", aliases=["长期预测盈利增长率", "long_term_eps_growth"])
class LongTermPredictedEarningsGrowthFactor(FactorBase):
    name = "long_term_predicted_earnings_growth"
    category = "financial"
    description = "长期预测盈利增长率 = (下年预测EPS - 当年预测EPS) / |当年预测EPS|"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        af = self.data_source.get_analyst_forecast(symbol, end_date=end_date)
        if af is None or af.empty:
            return pd.Series(dtype=float)

        forecast = af.sort_index()
        numeric_cols = forecast.select_dtypes(include="number").columns.tolist()
        eps_cols = [c for c in numeric_cols if "eps" in c.lower() or "mean" in c.lower()]
        if not eps_cols:
            eps_cols = numeric_cols
        if len(eps_cols) < 2:
            return pd.Series(dtype=float)

        forecast_vals = forecast[eps_cols].dropna(how="all").iloc[-1]
        if len(forecast_vals) < 2:
            return pd.Series(dtype=float)

        vals = forecast_vals.values[:2]
        if pd.isna(vals[0]) or abs(vals[0]) < 1e-10:
            return pd.Series(dtype=float)

        growth = safe_divide(vals[1] - vals[0], abs(vals[0]))
        idx = pd.DatetimeIndex([pd.Timestamp(end_date)]) if end_date else pd.DatetimeIndex([pd.Timestamp.now()])
        return pd.Series(growth, index=idx)


@FactorRegistry.register("predicted_earnings_to_price_ratio", aliases=["预测市盈率倒数", "forward_earnings_yield"])
class PredictedEarningsToPriceRatioFactor(FactorBase):
    name = "predicted_earnings_to_price_ratio"
    category = "financial"
    description = "预测市盈率倒数 = 当年预测EPS / 最新收盘价"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        af = self.data_source.get_analyst_forecast(symbol, end_date=end_date)
        if af is None or af.empty:
            return pd.Series(dtype=float)

        forecast = af.sort_index()
        numeric_cols = forecast.select_dtypes(include="number").columns.tolist()
        eps_cols = [c for c in numeric_cols if "eps" in c.lower() or "mean" in c.lower()]
        if not eps_cols:
            eps_cols = numeric_cols
        if not eps_cols:
            return pd.Series(dtype=float)

        forecast_eps = forecast[eps_cols[0]].dropna()
        if forecast_eps.empty:
            return pd.Series(dtype=float)

        eps_val = forecast_eps.iloc[-1]

        daily = self.data_source.get_stock_daily(symbol, end_date=end_date, count=1)
        if daily is None or daily.empty or "close" not in daily.columns:
            return pd.Series(dtype=float)
        close = daily["close"].iloc[-1]
        if pd.isna(close) or close < 1e-10:
            return pd.Series(dtype=float)

        ep = eps_val / close
        idx = pd.DatetimeIndex([pd.Timestamp(end_date)]) if end_date else pd.DatetimeIndex([pd.Timestamp.now()])
        return pd.Series(ep, index=idx)


@FactorRegistry.register("net_interest_expense", aliases=["净利息费用"])
class NetInterestExpenseFactor(FactorBase):
    name = "net_interest_expense"
    category = "financial"
    description = "净利息费用 = 利息支出 - 利息收入"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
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

@FactorRegistry.register("net_invest_cash_flow_ttm", aliases=["投资活动现金流量净额TTM"])
class NetInvestCashFlowTTMFactor(FactorBase):
    name = "net_invest_cash_flow_ttm"
    category = "financial"
    description = "投资活动现金流量净额TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        if cashflow.empty:
            return pd.Series(dtype=float)

        icf = _get_col(cashflow, [
            "投资活动产生的现金流量净额",
            "net_invest_cash_flow",
            "投资活动现金流量净额",
            "investing_cash_flow",
        ])
        if icf is None:
            return pd.Series(dtype=float)

        series = _ttm(icf)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("net_operate_cash_flow_per_share", aliases=["net_operate_cash_flow_per_share", "每股经营现金流"])
class NetOperateCashFlowPerShareFactor(FactorBase):
    name = "net_operate_cash_flow_per_share"
    category = "financial"
    description = "每股经营活动净现金流 = 经营活动产生的现金流量净额 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_df = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        ocf = None
        cashflow_df = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        if not cashflow_df.empty:
            ocf = _get_col(cashflow_df, [
                "经营活动产生的现金流量净额",
                "net_operate_cash_flow",
                "经营活动现金流量净额",
                "operating_cash_flow",
            ])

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

@FactorRegistry.register(
    "net_operate_cash_flow_ttm",
    aliases=["net_operate_cash_flow_ttm", "经营活动净现金流TTM"],
)
class NetOperateCashFlowTTMFactor(FactorBase):
    name = "net_operate_cash_flow_ttm"
    category = "financial"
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

@FactorRegistry.register("net_operate_cashflow_growth_rate", aliases=["经营活动现金流量净额增长率"])
class NetOperateCashflowGrowthRateFactor(FactorBase):
    name = "net_operate_cashflow_growth_rate"
    category = "financial"
    description = "经营活动现金流量净额增长率 = (今年OCF_TTM / 去年OCF_TTM) - 1"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        ocf_ttm_factor = FactorRegistry.get("net_operate_cash_flow_ttm")
        if ocf_ttm_factor is None:
            return pd.Series(dtype=float)

        sub_kwargs = {k: v for k, v in kwargs.items() if k != "count"}
        ocf_ttm = ocf_ttm_factor.compute(symbol, end_date=None, **sub_kwargs)
        if ocf_ttm.empty:
            return pd.Series(dtype=float)

        series = safe_divide(ocf_ttm, ocf_ttm.shift(4)) - 1

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("net_profit_margin_pct", aliases=["net_profit_margin_pct", "净利率%"])
class NetProfitMarginPctFactor(FactorBase):
    name = "net_profit_margin_pct"
    category = "financial"
    description = "净利润率%（净利润 / 营业收入 * 100）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "net_profit_margin" in indicators.columns:
            series = pd.to_numeric(indicators["net_profit_margin"], errors="coerce") * 100
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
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

@FactorRegistry.register(
    "net_profit_margin_q",
    aliases=["net_profit_margin_q", "净利率(单季)"],
)
class NetProfitRatioFactor(FactorBase):
    name = "net_profit_margin_q"
    category = "financial"
    description = "净利润率(单季) = 净利润 / 营业收入"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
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

@FactorRegistry.register(
    "net_profit_ttm",
    aliases=["net_profit_ttm", "净利润TTM"],
)
class NetProfitTTMFactor(FactorBase):
    name = "net_profit_ttm"
    category = "financial"
    description = "净利润TTM = 最近4个季度净利润之和"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        col = "adjusted_net_profit" if "adjusted_net_profit" in income.columns else "net_profit_parent" if "net_profit_parent" in income.columns else "net_profit"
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

@FactorRegistry.register("net_working_capital", aliases=["净运营资本"])
class NetWorkingCapitalFactor(FactorBase):
    name = "net_working_capital"
    category = "financial"
    description = "净运营资本 = 流动资产 - 流动负债"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        current_assets = _get_col(balance, ["total_current_assets", "current_assets", "流动资产合计", "流动资产"])
        current_liabilities = _get_col(balance, ["current_liabilities", "total_current_liabilities", "流动负债合计", "流动负债"])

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

@FactorRegistry.register("non_operating_net_profit_ttm", aliases=["营业外收支净额TTM"])
class NonOperatingNetProfitTTMFactor(FactorBase):
    name = "non_operating_net_profit_ttm"
    category = "financial"
    description = "营业外收支净额TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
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

@FactorRegistry.register("non_recurring_gain_loss", aliases=["非经常性损益"])
class NonRecurringGainLossFactor(FactorBase):
    name = "non_recurring_gain_loss"
    category = "financial"
    description = "非经常性损益 = 归母净利润 - 扣非净利润"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        np_parent = _get_col(income, ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润"])
        if np_parent is None:
            np_parent = _get_col(income, ["net_profit", "净利润"])

        deducted = _get_col(income, [
            "adjusted_net_profit",
            "扣除非经常性损益后的净利润",
            "扣非净利润",
        ])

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

@FactorRegistry.register("np_parent_company_owners_ttm", aliases=["归属于母公司股东的净利润TTM"])
class NpParentCompanyOwnersTTMFactor(FactorBase):
    name = "np_parent_company_owners_ttm"
    category = "financial"
    description = "归属于母公司股东的净利润TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        np_parent = _get_col(income, ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润"])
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

@FactorRegistry.register("ocf_to_op_profit", aliases=["ocf_to_operating_profit", "经营现金流/营业利润"])
class OCFTOOpProfitFactor(FactorBase):
    name = "ocf_to_op_profit"
    category = "financial"
    description = "经营现金流/营业利润"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            op_profit = _get_col(income, ["net_profit", "净利润"])
        if op_profit is None:
            return pd.Series(dtype=float)

        ocf = None
        try:
            cashflow = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
            if not cashflow.empty:
                ocf = _get_col(cashflow, [
                    "经营活动产生的现金流量净额",
                    "net_operate_cash_flow",
                    "经营活动现金流量净额",
                    "operating_cash_flow",
                ])
        except Exception as e:
            logger.warning(f"cashflow fetch failed: {e}")

        if ocf is None:
            ocf = pd.Series(np.nan, index=op_profit.index)

        series = safe_divide(ocf, op_profit)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("ocf_to_revenue", aliases=["ocf_to_revenue", "经营现金流/营收"])
class OCFTORevenueFactor(FactorBase):
    name = "ocf_to_revenue"
    category = "financial"
    description = "经营现金流/营业收入"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            revenue = _get_col(income, ["total_revenue", "营业总收入"])

        if net_profit is None or revenue is None:
            return pd.Series(dtype=float)

        ocf = None
        try:
            cashflow = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
            if not cashflow.empty:
                ocf = _get_col(cashflow, [
                    "经营活动产生的现金流量净额",
                    "net_operate_cash_flow",
                    "经营活动现金流量净额",
                    "operating_cash_flow",
                ])
        except Exception as e:
            logger.warning(f"cashflow fetch failed: {e}")

        if ocf is None:
            ocf = pd.Series(np.nan, index=revenue.index)

        series = safe_divide(ocf, revenue)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("operating_assets", aliases=["经营性资产"])
class OperatingAssetsFactor(FactorBase):
    name = "operating_assets"
    category = "financial"
    description = "经营性资产 = 总资产 - 金融资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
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

@FactorRegistry.register("operating_cost_ttm", aliases=["营业成本TTM"])
class OperatingCostTTMFactor(FactorBase):
    name = "operating_cost_ttm"
    category = "financial"
    description = "营业成本TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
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

@FactorRegistry.register(
    "operating_cycle",
    aliases=["营业周期"],
)
class OperatingCycleFactor(FactorBase):
    name = "operating_cycle"
    category = "financial"
    description = "营业周期 = 存货周转天数 + 应收账款周转天数"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")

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

@FactorRegistry.register("operating_liability", aliases=["经营性负债"])
class OperatingLiabilityFactor(FactorBase):
    name = "operating_liability"
    category = "financial"
    description = "经营性负债 = 总负债 - 金融负债"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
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


# ============================================================================
# 估值比率类因子
# ============================================================================

@FactorRegistry.register("operating_profit_per_share", aliases=["每股营业利润"])
class OperatingProfitPerShareFactor(FactorBase):
    name = "operating_profit_per_share"
    category = "financial"
    description = "每股营业利润 = 营业利润 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")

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

@FactorRegistry.register("operating_profit_per_share_ttm", aliases=["每股营业利润TTM"])
class OperatingProfitPerShareTTMFactor(FactorBase):
    name = "operating_profit_per_share_ttm"
    category = "financial"
    description = "每股营业利润TTM = 营业利润(TTM) / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")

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

        series = safe_divide(op_profit_ttm.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register(
    "operating_profit_ttm",
    aliases=["operating_profit_ttm", "营业利润TTM"],
)
class OperatingProfitTTMFactor(FactorBase):
    name = "operating_profit_ttm"
    category = "financial"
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

@FactorRegistry.register("operating_revenue_per_share", aliases=["operating_revenue_per_share", "每股营收"])
class OperatingRevenuePerShareFactor(FactorBase):
    name = "operating_revenue_per_share"
    category = "financial"
    description = "每股营业收入 = 营业收入 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_df = self.data_source.get_financial(symbol, table="balance", period="quarterly")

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

@FactorRegistry.register("operating_revenue_per_share_ttm", aliases=["每股营业收入TTM"])
class OperatingRevenuePerShareTTMFactor(FactorBase):
    name = "operating_revenue_per_share_ttm"
    category = "financial"
    description = "每股营业收入TTM = 营业收入(TTM) / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")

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

@FactorRegistry.register(
    "operating_revenue_ttm",
    aliases=["operating_revenue_ttm", "营业收入TTM"],
)
class OperatingRevenueTTMFactor(FactorBase):
    name = "operating_revenue_ttm"
    category = "financial"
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

@FactorRegistry.register("retained_earnings", aliases=["留存收益"])
class RetainedEarningsFactor(FactorBase):
    name = "retained_earnings"
    category = "financial"
    description = "留存收益 = 盈余公积金 + 未分配利润"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        surplus_reserve = _get_col(balance, ["surplus_reserve", "surplus_reserve_fund", "盈余公积金"])
        undistributed_profit = _get_col(balance, ["undistributed_profit", "UNASSIGN_RPOFIT", "未分配利润"])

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

@FactorRegistry.register("retained_earnings_per_share", aliases=["每股留存收益"])
class RetainedEarningsPerShareFactor(FactorBase):
    name = "retained_earnings_per_share"
    category = "financial"
    description = "每股留存收益 = 留存收益 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        re_factor = FactorRegistry.get("retained_earnings")
        if re_factor is None:
            return pd.Series(dtype=float)

        retained_earnings = re_factor.compute(symbol, end_date=None, **kwargs)
        if retained_earnings.empty:
            return pd.Series(dtype=float)

        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = retained_earnings.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(retained_earnings.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("retained_profit_per_share", aliases=["每股未分配利润"])
class RetainedProfitPerShareFactor(FactorBase):
    name = "retained_profit_per_share"
    category = "financial"
    description = "每股未分配利润 = 未分配利润 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")

        if balance.empty:
            return pd.Series(dtype=float)

        undistributed = _get_col(balance, ["undistributed_profit", "UNASSIGN_RPOFIT", "未分配利润"])
        if undistributed is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = undistributed.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(undistributed.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register(
    "rnoa_ttm",
    aliases=["rnoa_ttm", "RNOA"],
)
class RNOATTMFactor(FactorBase):
    name = "rnoa_ttm"
    category = "financial"
    description = "净经营资产收益率(TTM) = TTM经营利润 / 平均净经营资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")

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

        if "total_assets" not in balance.columns or "current_liabilities" not in balance.columns:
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

        ttm_op_profit = operating_profit.rolling(window=4, min_periods=4).sum()
        avg_noa = (net_operating_assets + net_operating_assets.shift(4)) / 2
        result = safe_divide(ttm_op_profit, avg_noa)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

@FactorRegistry.register(
    "roa_ebit_ttm",
)
class ROAEBITTTMFactor(FactorBase):
    name = "roa_ebit_ttm"
    category = "financial"
    description = "总资产收益率(TTM, EBIT口径) = TTM息税前利润 / 平均总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        if "total_profit" not in income.columns or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        ebit = income["total_profit"].astype(float)
        total_assets = balance["total_assets"].astype(float)

        common_idx = ebit.index.intersection(total_assets.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        ebit = ebit.loc[common_idx]
        total_assets = total_assets.loc[common_idx]

        ttm_ebit = ebit.rolling(window=4, min_periods=4).sum()
        avg_assets = (total_assets + total_assets.shift(4)) / 2
        result = safe_divide(ttm_ebit, avg_assets)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

@FactorRegistry.register("roa_pct", aliases=["roa_percentage", "ROA%", "总资产收益率%"])
class ROAPctFactor(FactorBase):
    name = "roa_pct"
    category = "financial"
    description = "总资产收益率%（净利润 / 总资产 * 100）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "roa" in indicators.columns:
            series = pd.to_numeric(indicators["roa"], errors="coerce") * 100
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        total_assets = _get_col(balance, ["total_assets", "资产总计", "总资产"])

        if net_profit is None or total_assets is None:
            return pd.Series(dtype=float)

        common_idx = net_profit.index.intersection(total_assets.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        avg_assets = (total_assets.loc[common_idx] + total_assets.loc[common_idx].shift(1)) / 2
        # Annualize quarterly ROA to match indicator path
        series = safe_divide(net_profit.loc[common_idx], avg_assets) * 4 * 100

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register(
    "roa_ttm",
    aliases=["roa_ttm", "ROA", "总资产收益率"],
)
class ROATTMFactor(FactorBase):
    name = "roa_ttm"
    category = "financial"
    description = "总资产收益率(TTM) = TTM净利润 / 平均总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")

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

        ttm_profit = net_profit.rolling(window=4, min_periods=4).sum()
        avg_assets = (total_assets + total_assets.shift(4)) / 2
        result = safe_divide(ttm_profit, avg_assets)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

@FactorRegistry.register(
    "roe",
    aliases=["roe", "ROE", "净资产收益率"],
)
class ROEFactor(FactorBase):
    name = "roe"
    category = "financial"
    description = "净资产收益率 = 净利润 / 平均净资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        if net_profit is None:
            return pd.Series(dtype=float)

        equity = _get_col(balance, ["total_equity", "equity_parent", "归属于母公司股东的权益"])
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

@FactorRegistry.register("roe_pct", aliases=["roe_percentage", "ROE%", "净资产收益率%"])
class ROEPctFactor(FactorBase):
    name = "roe_pct"
    category = "financial"
    description = "净资产收益率%（净利润 / 净资产 * 100）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "roe" in indicators.columns:
            series = pd.to_numeric(indicators["roe"], errors="coerce") * 100
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        total_equity = _get_col(balance, ["total_equity", "股东权益合计", "净资产"])

        if net_profit is None or total_equity is None:
            return pd.Series(dtype=float)

        common_idx = net_profit.index.intersection(total_equity.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        avg_equity = (total_equity.loc[common_idx] + total_equity.loc[common_idx].shift(1)) / 2
        # Annualize quarterly ROE to match indicator path
        series = safe_divide(net_profit.loc[common_idx], avg_equity) * 4 * 100

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register(
    "roic_ttm",
    aliases=["roic_ttm", "ROIC", "投入资本回报率"],
)
class ROICTTMFactor(FactorBase):
    name = "roic_ttm"
    category = "financial"
    description = "投入资本回报率(TTM) = TTM息前税后利润 / 平均投入资本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        if "total_profit" not in income.columns or "total_equity" not in balance.columns:
            return pd.Series(dtype=float)

        ebit = income["total_profit"].astype(float)
        total_equity = balance["total_equity"].astype(float)
        total_liabilities = balance.get("total_liabilities", pd.Series(np.nan, index=balance.index)).astype(float)
        accounts_payable = balance.get("accounts_payable", pd.Series(0.0, index=balance.index)).astype(float)

        common_idx = ebit.index.intersection(total_equity.index).intersection(total_liabilities.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        ebit = ebit.loc[common_idx]
        total_equity = total_equity.loc[common_idx]
        total_liabilities = total_liabilities.loc[common_idx]
        accounts_payable = accounts_payable.loc[common_idx]

        invested_capital = total_equity + total_liabilities - accounts_payable
        avg_invested_capital = (invested_capital + invested_capital.shift(4)) / 2

        ttm_ebit = ebit.rolling(window=4, min_periods=4).sum()
        result = safe_divide(ttm_ebit, avg_invested_capital)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

@FactorRegistry.register("sale_expense_ttm", aliases=["销售费用TTM"])
class SaleExpenseTTMFactor(FactorBase):
    name = "sale_expense_ttm"
    category = "financial"
    description = "销售费用TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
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

@FactorRegistry.register("sales_to_price_ratio", aliases=["营收市值比"])
class SalesToPriceRatioFactor(FactorBase):
    name = "sales_to_price_ratio"
    category = "financial"
    description = "营收市值比 = 1 / ps_ratio(ttm)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        valuation = self.data_source.get_valuation(symbol, end_date=end_date)
        if valuation.empty:
            return pd.Series(dtype=float)

        if "ps_ratio" not in valuation.columns:
            return pd.Series(dtype=float)

        ps = valuation["ps_ratio"].astype(float)
        series = safe_divide(1.0, ps)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


# ============================================================================
# 成长因子扩展
# ============================================================================

@FactorRegistry.register("surplus_reserve_fund_per_share", aliases=["每股盈余公积金"])
class SurplusReserveFundPerShareFactor(FactorBase):
    name = "surplus_reserve_fund_per_share"
    category = "financial"
    description = "每股盈余公积金 = 盈余公积金 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")

        if balance.empty:
            return pd.Series(dtype=float)

        surplus = _get_col(balance, ["surplus_reserve", "surplus_reserve_fund", "盈余公积金"])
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

@FactorRegistry.register("total_asset_growth_rate", aliases=["总资产增长率"])
class TotalAssetGrowthRateFactor(FactorBase):
    name = "total_asset_growth_rate"
    category = "financial"
    description = "总资产增长率 = 总资产 / 总资产_4季度前 - 1"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        total_assets = _get_col(balance, ["total_assets", "资产总计", "总资产"])
        if total_assets is None:
            return pd.Series(dtype=float)

        series = safe_divide(total_assets, total_assets.shift(4)) - 1

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register(
    "total_asset_turnover",
    aliases=["total_asset_turnover", "总资产周转率"],
)
class TotalAssetTurnoverFactor(FactorBase):
    name = "total_asset_turnover"
    category = "financial"
    description = "总资产周转率 = 营业收入 / 平均总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")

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

@FactorRegistry.register("total_operating_cost_per_share", aliases=["total_operating_cost_per_share", "每股营业总成本"])
class TotalOperatingCostPerShareFactor(FactorBase):
    name = "total_operating_cost_per_share"
    category = "financial"
    description = "每股营业总成本 = 营业总成本 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_df = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        if income_df.empty:
            return pd.Series(dtype=float)

        total_cost = _get_col(income_df, [
            "营业总成本",
            "total_operating_cost",
        ])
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


@FactorRegistry.register(
    "total_operating_cost_ttm",
    aliases=["total_operating_cost_ttm", "营业总成本TTM"],
)
class TotalOperatingCostTTMFactor(FactorBase):
    name = "total_operating_cost_ttm"
    category = "financial"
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

@FactorRegistry.register("total_operating_revenue_per_share", aliases=["每股营业总收入"])
class TotalOperatingRevenuePerShareFactor(FactorBase):
    name = "total_operating_revenue_per_share"
    category = "financial"
    description = "每股营业总收入 = 营业总收入 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income, ["total_revenue", "营业总收入"])
        if revenue is None:
            revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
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

@FactorRegistry.register("total_operating_revenue_per_share_ttm", aliases=["每股营业总收入TTM"])
class TotalOperatingRevenuePerShareTTMFactor(FactorBase):
    name = "total_operating_revenue_per_share_ttm"
    category = "financial"
    description = "每股营业总收入TTM = 营业总收入(TTM) / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income, ["total_revenue", "营业总收入"])
        if revenue is None:
            revenue = _get_col(income, ["operating_revenue", "营业收入"])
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

@FactorRegistry.register("total_operating_revenue_ttm", aliases=["营业总收入TTM"])
class TotalOperatingRevenueTTMFactor(FactorBase):
    name = "total_operating_revenue_ttm"
    category = "financial"
    description = "营业总收入TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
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

@FactorRegistry.register("total_profit_growth_rate", aliases=["利润总额增长率"])
class TotalProfitGrowthRateFactor(FactorBase):
    name = "total_profit_growth_rate"
    category = "financial"
    description = "利润总额增长率 = (今年利润总额TTM / 去年利润总额TTM) - 1"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        tp_ttm_factor = FactorRegistry.get("total_profit_ttm")
        if tp_ttm_factor is None:
            return pd.Series(dtype=float)

        sub_kwargs = {k: v for k, v in kwargs.items() if k != "count"}
        tp_ttm = tp_ttm_factor.compute(symbol, end_date=None, **sub_kwargs)
        if tp_ttm.empty:
            return pd.Series(dtype=float)

        series = safe_divide(tp_ttm, tp_ttm.shift(4)) - 1

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

@FactorRegistry.register("total_profit_ttm", aliases=["利润总额TTM"])
class TotalProfitTTMFactor(FactorBase):
    name = "total_profit_ttm"
    category = "financial"
    description = "利润总额TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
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

@FactorRegistry.register("value_change_profit_ttm", aliases=["价值变动净收益TTM"])
class ValueChangeProfitTTMFactor(FactorBase):
    name = "value_change_profit_ttm"
    category = "financial"
    description = "价值变动净收益TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        vcp = _get_col(income, ["fair_value_change_income", "FAIRVALUE_CHANGE_INCOME", "value_change_profit", "价值变动净收益", "公允价值变动收益"])
        if vcp is None:
            return pd.Series(dtype=float)

        series = _ttm(vcp)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


__all__ = [
    # TTM 类基础因子
    "NetWorkingCapitalFactor",
    "TotalOperatingRevenueTTMFactor",
    "OperatingProfitTTMFactor",
    "NetOperateCashFlowTTMFactor",
    "OperatingRevenueTTMFactor",
    "SaleExpenseTTMFactor",
    "GrossProfitTTMFactor",
    "TotalOperatingCostTTMFactor",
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
    "SalesToPriceRatioFactor",
    # 成长因子扩展
    "TotalAssetGrowthRateFactor",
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
    "TotalOperatingRevenuePerShareTTMFactor",
    "CashAndEquivalentsPerShareFactor",
    "SurplusReserveFundPerShareFactor",
    "RetainedProfitPerShareFactor",
    "OperatingRevenuePerShareTTMFactor",
    "NetAssetPerShareFactor",
    "TotalOperatingRevenuePerShareFactor",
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

