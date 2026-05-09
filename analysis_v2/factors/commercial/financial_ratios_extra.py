"""
财报比率因子 (第二组) — 使用真实数据源接口

这些因子通过 AbstractDataSource 获取真实财务数据：
- get_financial(table="income")    → 利润表
- get_financial(table="balance")   → 资产负债表
- get_financial(table="cashflow")  → 现金流量表
- get_valuation()                  → 市值等估值数据

✅ 已使用真实数据源 (非Mock)
"""
from __future__ import annotations
from typing import Optional
import pandas as pd
import numpy as np

from analysis_v2.factors.base import FactorBase, FactorRegistry
from analysis_v2.core.utils import safe_divide, calc_ttm


def _col(df: pd.DataFrame, candidates: list[str]) -> Optional[pd.Series]:
    """从 DataFrame 中按候选列名查找并返回 Series。"""
    if df is None or df.empty:
        return None
    for col in candidates:
        if col in df.columns:
            return df[col].astype(float)
    return None


def _ttm(series: pd.Series) -> pd.Series:
    """计算TTM值（使用核心工具类的去累计逻辑）。"""
    return calc_ttm(series)


# ============================================================================
#  1. 长期负债 / 总资产
# ============================================================================
@FactorRegistry.register("long_debt_to_asset_ratio", aliases=["长期负债与总资产比"])
class LongDebtToAssetRatioFactor(FactorBase):
    name = "long_debt_to_asset_ratio"
    category = "financial"
    description = "长期负债/总资产 = long_term_debt / total_assets"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        ltd = _col(balance, ["long_term_debt", "长期借款"])
        ta = _col(balance, ["total_assets", "资产总计"])
        if ltd is None or ta is None:
            return pd.Series(dtype=float)

        common = ltd.index.intersection(ta.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(ltd.loc[common], ta.loc[common])

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  2. 长期负债 / 营运资本
# ============================================================================
@FactorRegistry.register("long_debt_to_working_capital_ratio", aliases=["长期负债与营运资本比"])
class LongDebtToWorkingCapitalRatioFactor(FactorBase):
    name = "long_debt_to_working_capital_ratio"
    category = "financial"
    description = "长期负债/营运资本 = long_term_debt / (current_assets - current_liabilities)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        ltd = _col(balance, ["long_term_debt", "长期借款"])
        ca = _col(balance, ["current_assets", "流动资产合计", "流动资产"])
        cl = _col(balance, ["current_liabilities", "流动负债合计", "流动负债"])
        if any(x is None for x in [ltd, ca, cl]):
            return pd.Series(dtype=float)

        common = ltd.index.intersection(ca.index).intersection(cl.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        working_capital = ca.loc[common] - cl.loc[common]
        result = safe_divide(ltd.loc[common], working_capital)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  3. 超速动比率 = (货币资金+交易性金融资产)/流动负债
# ============================================================================
@FactorRegistry.register("super_quick_ratio", aliases=["超速动比率"])
class SuperQuickRatioFactor(FactorBase):
    name = "super_quick_ratio"
    category = "financial"
    description = "超速动比率 = cash_equivalents / current_liabilities"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        cash = _col(balance, ["cash_equivalents", "货币资金"])
        cl = _col(balance, ["current_liabilities", "流动负债合计", "流动负债"])
        if cash is None or cl is None:
            return pd.Series(dtype=float)

        common = cash.index.intersection(cl.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(cash.loc[common], cl.loc[common])

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  4. 经营CF / 总市值
# ============================================================================
@FactorRegistry.register("cash_earnings_to_price_ratio", aliases=["现金流市值比"])
class CashEarningsToPriceRatioFactor(FactorBase):
    name = "cash_earnings_to_price_ratio"
    category = "financial"
    description = "经营CF/总市值 = operating_cash_flow / market_cap"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        if cashflow.empty:
            return pd.Series(dtype=float)

        ocf = _col(cashflow, ["operating_cash_flow", "operating_cf", "经营活动产生的现金流量净额"])
        if ocf is None:
            return pd.Series(dtype=float)

        valuation = self.data_source.get_valuation(symbol, end_date=end_date)
        if valuation.empty or "market_cap" not in valuation.columns:
            return pd.Series(dtype=float)

        mcap = valuation["market_cap"].astype(float)
        mcap_ye = mcap.reindex(ocf.index, method="ffill")
        common = ocf.index.intersection(mcap_ye.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(ocf.loc[common], mcap_ye.loc[common])

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  5. 经营CF TTM / 总负债
# ============================================================================
@FactorRegistry.register(
    "net_operate_cash_flow_to_total_liability",
    aliases=["经营现金流与总负债比"],
)
class NetOperateCashFlowToTotalLiabilityFactor(FactorBase):
    name = "net_operate_cash_flow_to_total_liability"
    category = "financial"
    description = "经营CF TTM/总负债 = operating_cash_flow / total_liabilities"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        cashflow = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        if balance.empty or cashflow.empty:
            return pd.Series(dtype=float)

        ocf = _col(cashflow, ["operating_cash_flow", "operating_cf", "经营活动产生的现金流量净额"])
        tl = _col(balance, ["total_liabilities", "负债合计"])
        if ocf is None or tl is None:
            return pd.Series(dtype=float)

        common = ocf.index.intersection(tl.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(ocf.loc[common], tl.loc[common])

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  6. 经营CF TTM / 流动负债
# ============================================================================
@FactorRegistry.register(
    "net_operate_cash_flow_to_total_current_liability",
    aliases=["经营现金流与流动负债比"],
)
class NetOperateCashFlowToTotalCurrentLiabilityFactor(FactorBase):
    name = "net_operate_cash_flow_to_total_current_liability"
    category = "financial"
    description = "经营CF TTM/流动负债 = operating_cash_flow / current_liabilities"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        cashflow = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        if balance.empty or cashflow.empty:
            return pd.Series(dtype=float)

        ocf = _col(cashflow, ["operating_cash_flow", "operating_cf", "经营活动产生的现金流量净额"])
        cl = _col(balance, ["current_liabilities", "流动负债合计", "流动负债"])
        if ocf is None or cl is None:
            return pd.Series(dtype=float)

        common = ocf.index.intersection(cl.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(ocf.loc[common], cl.loc[common])

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  7. 经营CF TTM / 净债务
# ============================================================================
@FactorRegistry.register(
    "net_operate_cash_flow_to_net_debt",
    aliases=["经营现金流与净债务比"],
)
class NetOperateCashFlowToNetDebtFactor(FactorBase):
    name = "net_operate_cash_flow_to_net_debt"
    category = "financial"
    description = "经营CF TTM/净债务 = operating_cash_flow / (total_liabilities - cash_equivalents)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        cashflow = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        if balance.empty or cashflow.empty:
            return pd.Series(dtype=float)

        ocf = _col(cashflow, ["operating_cash_flow", "operating_cf", "经营活动产生的现金流量净额"])
        tl = _col(balance, ["total_liabilities", "负债合计"])
        cash = _col(balance, ["cash_equivalents", "货币资金"])
        if any(x is None for x in [ocf, tl, cash]):
            return pd.Series(dtype=float)

        common = ocf.index.intersection(tl.index).intersection(cash.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        net_debt = tl.loc[common] - cash.loc[common]
        result = safe_divide(ocf.loc[common], net_debt)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  8. 经营CF / 总负债 (coverage)
# ============================================================================
@FactorRegistry.register(
    "net_operating_cash_flow_coverage",
    aliases=["经营现金流覆盖比率"],
)
class NetOperatingCashFlowCoverageFactor(FactorBase):
    name = "net_operating_cash_flow_coverage"
    category = "financial"
    description = "经营CF/总负债 = operating_cash_flow / total_liabilities"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        cashflow = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        if balance.empty or cashflow.empty:
            return pd.Series(dtype=float)

        ocf = _col(cashflow, ["operating_cash_flow", "operating_cf", "经营活动产生的现金流量净额"])
        tl = _col(balance, ["total_liabilities", "负债合计"])
        if ocf is None or tl is None:
            return pd.Series(dtype=float)

        common = ocf.index.intersection(tl.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(ocf.loc[common], tl.loc[common])

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  9. 存货周转率 = 营业成本 / 平均存货
# ============================================================================
@FactorRegistry.register("inventory_turnover_rate", aliases=["存货周转率"])
class InventoryTurnoverRateFactor(FactorBase):
    name = "inventory_turnover_rate"
    category = "financial"
    description = "存货周转率 = 营业成本 / 平均存货"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        cost = _col(income, ["operating_cost", "营业成本"])
        inv = _col(balance, ["inventory", "存货"])
        if cost is None or inv is None:
            return pd.Series(dtype=float)

        common = cost.index.intersection(inv.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        cost = cost.loc[common]
        inv = inv.loc[common]
        avg_inv = (inv + inv.shift(1)) / 2
        result = safe_divide(cost, avg_inv)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  10. 总资产周转率TTM = 营收TTM / 平均总资产
# ============================================================================
@FactorRegistry.register("asset_turnover_ttm", aliases=["总资产周转率TTM"])
class AssetTurnoverTTMFactor(FactorBase):
    name = "asset_turnover_ttm"
    category = "financial"
    description = "总资产周转率TTM = 营业收入 / 平均总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        revenue = _col(income, ["operating_revenue", "total_revenue", "营业收入", "营业总收入"])
        ta = _col(balance, ["total_assets", "资产总计"])
        if revenue is None or ta is None:
            return pd.Series(dtype=float)

        common = revenue.index.intersection(ta.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common]
        ta = ta.loc[common]
        avg_ta = (ta + ta.shift(1)) / 2
        result = safe_divide(revenue, avg_ta)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  11. 流动比率 = 流动资产 / 流动负债
# ============================================================================
@FactorRegistry.register("current_ratio", aliases=["流动比率"])
class CurrentRatioFactor(FactorBase):
    name = "current_ratio"
    category = "financial"
    description = "流动比率 = 流动资产 / 流动负债"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        ca = _col(balance, ["current_assets", "流动资产合计", "流动资产"])
        cl = _col(balance, ["current_liabilities", "流动负债合计", "流动负债"])
        if ca is None or cl is None:
            return pd.Series(dtype=float)

        common = ca.index.intersection(cl.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(ca.loc[common], cl.loc[common])

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  12. 速动比率 = (流动资产 - 存货) / 流动负债
# ============================================================================
@FactorRegistry.register("quick_ratio", aliases=["速动比率"])
class QuickRatioFactor(FactorBase):
    name = "quick_ratio"
    category = "financial"
    description = "速动比率 = (流动资产 - 存货) / 流动负债"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        ca = _col(balance, ["current_assets", "流动资产合计", "流动资产"])
        inv = _col(balance, ["inventory", "存货"])
        cl = _col(balance, ["current_liabilities", "流动负债合计", "流动负债"])
        if any(x is None for x in [ca, inv, cl]):
            return pd.Series(dtype=float)

        common = ca.index.intersection(inv.index).intersection(cl.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        quick_assets = ca.loc[common] - inv.loc[common]
        result = safe_divide(quick_assets, cl.loc[common])

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  13. ROE TTM = 净利润TTM / 平均净资产
# ============================================================================
@FactorRegistry.register("roe_ttm", aliases=["净资产收益率TTM"])
class RoeTTMFactor(FactorBase):
    name = "roe_ttm"
    category = "financial"
    description = "ROE TTM = 净利润TTM / 平均净资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        np_parent = _col(income, ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润"])
        te = _col(balance, ["total_equity", "股东权益合计", "所有者权益合计"])
        if np_parent is None or te is None:
            return pd.Series(dtype=float)

        np_ttm = _ttm(np_parent)

        common = np_ttm.index.intersection(te.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        np_ttm = np_ttm.loc[common]
        te = te.loc[common]
        avg_te = (te + te.shift(1)) / 2
        result = safe_divide(np_ttm, avg_te)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  14. ROA TTM = 净利润TTM / 平均总资产
# ============================================================================
@FactorRegistry.register("roa_ttm", aliases=["总资产收益率TTM"])
class RoaTTMFactor(FactorBase):
    name = "roa_ttm"
    category = "financial"
    description = "ROA TTM = 净利润TTM / 平均总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        np_parent = _col(income, ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润"])
        ta = _col(balance, ["total_assets", "资产总计"])
        if np_parent is None or ta is None:
            return pd.Series(dtype=float)

        np_ttm = _ttm(np_parent)

        common = np_ttm.index.intersection(ta.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        np_ttm = np_ttm.loc[common]
        ta = ta.loc[common]
        avg_ta = (ta + ta.shift(1)) / 2
        result = safe_divide(np_ttm, avg_ta)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result


# ============================================================================
#  15. ROIC TTM = 营业利润*(1-0.25) / (净债务 + 净资产)
# ============================================================================
@FactorRegistry.register("roic_ttm", aliases=["投入资本回报率TTM"])
class RoicTTMFactor(FactorBase):
    name = "roic_ttm"
    category = "financial"
    description = "ROIC TTM = 营业利润*(1-0.25) / (净债务+净资产)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        op = _col(income, ["operating_profit", "营业利润"])
        tl = _col(balance, ["total_liabilities", "负债合计"])
        cash = _col(balance, ["cash_equivalents", "货币资金"])
        te = _col(balance, ["total_equity", "股东权益合计", "所有者权益合计"])
        if any(x is None for x in [op, tl, cash, te]):
            return pd.Series(dtype=float)

        common = op.index.intersection(tl.index).intersection(cash.index).intersection(te.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        op = op.loc[common]
        tl = tl.loc[common]
        cash = cash.loc[common]
        te = te.loc[common]

        net_debt = tl - cash
        invested_capital = net_debt + te
        numerator = op * 0.75
        result = safe_divide(numerator, invested_capital)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)
        return result
