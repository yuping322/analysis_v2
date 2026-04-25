"""
每股类因子模块

实现：
- adjusted_profit_per_share      每股扣非净利润
- net_operate_cash_flow_per_share  每股经营活动净现金流
- operating_revenue_per_share    每股营业收入
- total_operating_cost_per_share  每股营业总成本

数据通过 AbstractDataSource 抽象接口获取：
- get_financial(table="income")    → 利润表
- get_financial(table="balance")    → 资产负债表
- get_financial(table="cashflow")  → 现金流量表
"""

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide


def _get_col(df: pd.DataFrame, candidates: list[str]) -> Optional[pd.Series]:
    """从 DataFrame 中按候选列名查找并返回 Series。"""
    for col in candidates:
        if col in df.columns:
            return df[col].astype(float)
    return None


def _get_total_shares(income: pd.DataFrame, balance: pd.DataFrame) -> Optional[pd.Series]:
    """获取总股本，优先从利润表获取，回退资产负债表。"""
    shares = _get_col(income, ["total_shares", "总股本", "期末总股本"])
    if shares is None:
        shares = _get_col(balance, ["total_shares", "总股本", "期末总股本"])
    return shares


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


@FactorRegistry.register("net_operate_cash_flow_per_share", aliases=["net_operate_cash_flow_per_share", "每股经营现金流"])
class NetOperateCashFlowPerShareFactor(FactorBase):
    name = "net_operate_cash_flow_per_share"
    category = "financial"
    description = "每股经营活动净现金流 = 经营活动产生的现金流量净额 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_df = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        ocf = None
        try:
            cashflow_df = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
            if not cashflow_df.empty:
                ocf = _get_col(cashflow_df, [
                    "经营活动产生的现金流量净额",
                    "net_operate_cash_flow",
                    "经营活动现金流量净额",
                    "operating_cash_flow",
                ])
        except Exception:
            pass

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


__all__ = [
    "AdjustedProfitPerShareFactor",
    "NetOperateCashFlowPerShareFactor",
    "OperatingRevenuePerShareFactor",
    "TotalOperatingCostPerShareFactor",
]
