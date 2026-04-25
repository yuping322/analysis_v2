"""
财务因子模块

实现：
- gross_income_ratio              销售毛利率
- inventory_turnover              存货周转率
- account_receivable_turnover     应收账款周转率
- total_asset_turnover            总资产周转率
- net_profit_ratio                净利润率
- roe                             净资产收益率
- roa_ttm                         总资产收益率（TTM）
- rnoa_ttm                        净经营资产收益率（TTM）

数据通过 AbstractDataSource 抽象接口获取：
- get_financial(table="income")   → 利润表
- get_financial(table="balance")  → 资产负债表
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
        "每股收益": "eps",
        "基本每股收益": "eps_basic",
        "销售费用": "sale_expense",
        "管理费用": "admin_expense",
        "财务费用": "financial_expense",
        "净利率": "net_profit_ratio",
        "销售毛利率": "gross_profit_margin",
    }

    for old, new in field_map.items():
        if old in df.columns and new not in df.columns:
            df[new] = pd.to_numeric(df[old], errors="coerce")

    df = df.sort_index()
    return df


def _normalize_balance(df: pd.DataFrame) -> pd.DataFrame:
    """标准化资产负债表字段。"""
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()

    field_map = {
        "资产总计": "total_assets",
        "负债合计": "total_liabilities",
        "股东权益合计": "total_equity",
        "所有者权益合计": "total_equity",
        "归属于母公司股东权益合计": "equity_parent",
        "流动资产合计": "current_assets",
        "流动负债合计": "current_liabilities",
        "存货": "inventory",
        "应收账款": "accounts_receivable",
        "应付账款": "accounts_payable",
        "长期借款": "long_term_debt",
        "非流动负债合计": "non_current_liabilities",
        "未分配利润": "retained_earnings",
        "货币资金": "cash_and_equivalents",
        "交易性金融资产": "financial_assets",
        "短期借款": "short_term_debt",
        "一年内到期的非流动负债": "non_current_liabilities_in_one_year",
        "应收票据": "notes_receivable",
        "预付账款": "prepayments",
        "其他应收款": "other_receivables",
        "应付票据": "notes_payable",
        "预收账款": "advance_receipts",
        "其他应付款": "other_payables",
        "应交税费": "taxes_payable",
        "长期应付款": "long_term_payables",
    }

    for old, new in field_map.items():
        if old in df.columns and new not in df.columns:
            df[new] = pd.to_numeric(df[old], errors="coerce")

    df = df.sort_index()
    return df


def _get_revenue(income: pd.DataFrame) -> Optional[pd.Series]:
    """获取营业收入，优先 operating_revenue，回退 total_revenue。"""
    if "operating_revenue" in income.columns:
        return income["operating_revenue"].astype(float)
    if "total_revenue" in income.columns:
        return income["total_revenue"].astype(float)
    return None


@FactorRegistry.register(
    "gross_income_ratio",
    aliases=["gross_income_ratio", "gross_profit_margin", "毛利率"],
)
class GrossIncomeRatioFactor(FactorBase):
    name = "gross_income_ratio"
    category = "fundamentals"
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


@FactorRegistry.register(
    "inventory_turnover",
    aliases=["inventory_turnover", "存货周转率"],
)
class InventoryTurnoverFactor(FactorBase):
    name = "inventory_turnover"
    category = "fundamentals"
    description = "存货周转率 = 营业成本 / 平均存货"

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
    "account_receivable_turnover",
    aliases=["account_receivable_turnover", "应收账款周转率"],
)
class AccountReceivableTurnoverFactor(FactorBase):
    name = "account_receivable_turnover"
    category = "fundamentals"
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
    "total_asset_turnover",
    aliases=["total_asset_turnover", "总资产周转率"],
)
class TotalAssetTurnoverFactor(FactorBase):
    name = "total_asset_turnover"
    category = "fundamentals"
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


@FactorRegistry.register(
    "net_profit_ratio",
    aliases=["net_profit_ratio", "net_profit_margin", "净利率"],
)
class NetProfitRatioFactor(FactorBase):
    name = "net_profit_ratio"
    category = "fundamentals"
    description = "净利润率 = 净利润 / 营业收入"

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
    "roe",
    aliases=["roe", "ROE", "净资产收益率"],
)
class ROEFactor(FactorBase):
    name = "roe"
    category = "fundamentals"
    description = "净资产收益率 = 净利润 / 平均净资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        if "net_profit" not in income.columns or "total_equity" not in balance.columns:
            return pd.Series(dtype=float)

        net_profit = income["net_profit"].astype(float)
        equity = balance["total_equity"].astype(float)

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


@FactorRegistry.register(
    "roa_ttm",
    aliases=["roa_ttm", "ROA", "总资产收益率"],
)
class ROATTMFactor(FactorBase):
    name = "roa_ttm"
    category = "fundamentals"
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
    "rnoa_ttm",
    aliases=["rnoa_ttm", "RNOA"],
)
class RNOATTMFactor(FactorBase):
    name = "rnoa_ttm"
    category = "fundamentals"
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
    "accounts_payable_turnover_days",
    aliases=["accounts_payable_turnover_days", "应付账款周转天数"],
)
class AccountsPayableTurnoverDaysFactor(FactorBase):
    name = "accounts_payable_turnover_days"
    category = "fundamentals"
    description = "应付账款周转天数 = 365 / (营业成本 / 平均应付账款)"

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
        result = safe_divide(365, turnover)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register(
    "inventory_turnover_days",
    aliases=["inventory_turnover_days", "存货周转天数"],
)
class InventoryTurnoverDaysFactor(FactorBase):
    name = "inventory_turnover_days"
    category = "fundamentals"
    description = "存货周转天数 = 365 / 存货周转率"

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


@FactorRegistry.register(
    "operating_cycle",
    aliases=["OperatingCycle", "operating_cycle", "营业周期"],
)
class OperatingCycleFactor(FactorBase):
    name = "operating_cycle"
    category = "fundamentals"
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


@FactorRegistry.register(
    "roic_ttm",
    aliases=["roic_ttm", "ROIC", "投入资本回报率"],
)
class ROICTTMFactor(FactorBase):
    name = "roic_ttm"
    category = "fundamentals"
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


@FactorRegistry.register(
    "roa_ebit_ttm",
    aliases=["ROAEBITTTM", "roa_ebit_ttm"],
)
class ROAEBITTTMFactor(FactorBase):
    name = "roa_ebit_ttm"
    category = "fundamentals"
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


@FactorRegistry.register(
    "retained_earnings",
    aliases=["retained_earnings", "未分配利润"],
)
class RetainedEarningsFactor(FactorBase):
    name = "retained_earnings"
    category = "fundamentals"
    description = "未分配利润"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)

        if balance.empty:
            return pd.Series(dtype=float)

        if "retained_earnings" not in balance.columns:
            return pd.Series(dtype=float)

        result = balance["retained_earnings"].astype(float)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register(
    "net_debt",
    aliases=["net_debt", "净债务"],
)
class NetDebtFactor(FactorBase):
    name = "net_debt"
    category = "fundamentals"
    description = "净债务 = 有息负债 - 货币资金"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)

        if balance.empty:
            return pd.Series(dtype=float)

        short_term_debt = balance.get("short_term_debt", pd.Series(0.0, index=balance.index)).astype(float)
        long_term_debt = balance.get("long_term_debt", pd.Series(0.0, index=balance.index)).astype(float)
        cash = balance.get("cash_and_equivalents", pd.Series(0.0, index=balance.index)).astype(float)

        result = short_term_debt + long_term_debt - cash

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register(
    "financial_assets",
    aliases=["financial_assets", "金融资产"],
)
class FinancialAssetsFactor(FactorBase):
    name = "financial_assets"
    category = "fundamentals"
    description = "金融资产（交易性金融资产）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)

        if balance.empty:
            return pd.Series(dtype=float)

        if "financial_assets" not in balance.columns:
            return pd.Series(dtype=float)

        result = balance["financial_assets"].astype(float)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register(
    "operating_liability",
    aliases=["operating_liability", "经营负债"],
)
class OperatingLiabilityFactor(FactorBase):
    name = "operating_liability"
    category = "fundamentals"
    description = "经营负债 = 总负债 - 有息负债"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)

        if balance.empty:
            return pd.Series(dtype=float)

        total_liab = balance.get("total_liabilities", pd.Series(np.nan, index=balance.index)).astype(float)
        short_term_debt = balance.get("short_term_debt", pd.Series(0.0, index=balance.index)).astype(float)
        long_term_debt = balance.get("long_term_debt", pd.Series(0.0, index=balance.index)).astype(float)

        result = total_liab - short_term_debt - long_term_debt

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


__all__ = [
    "GrossIncomeRatioFactor",
    "InventoryTurnoverFactor",
    "AccountReceivableTurnoverFactor",
    "TotalAssetTurnoverFactor",
    "NetProfitRatioFactor",
    "ROEFactor",
    "ROATTMFactor",
    "RNOATTMFactor",
    "AccountsPayableTurnoverDaysFactor",
    "InventoryTurnoverDaysFactor",
    "OperatingCycleFactor",
    "ROICTTMFactor",
    "ROAEBITTTMFactor",
    "RetainedEarningsFactor",
    "NetDebtFactor",
    "FinancialAssetsFactor",
    "OperatingLiabilityFactor",
]
