"""
财报比率因子 — 匹配商业数据源的财务类因子

这些因子可通过现有财务报表数据计算。
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd

from analysis_v2.core.fin_cache import (
    _df_key,
    _norm_balance_cache,
    _norm_cashflow_cache,
    _norm_income_cache,
)
from analysis_v2.core.fin_cache import (
    get_col as _cached_col,
)
from analysis_v2.core.fin_cache import (
    get_ttm as _cached_ttm,
)
from analysis_v2.core.utils import safe_divide
from analysis_v2.factor_batch._group_rolling import rolling_mean as _rolling_mean
from analysis_v2.factors.base import Factor, FactorRegistry
from analysis_v2.factors.context import DataContext
from analysis_v2.factors.financial_cube_bases import (
    FinancialCubePanelYieldFactor,
    FinancialCubePassthroughPerShareFactor,
    FinancialCubeYoYGrowthFactor,
    FinancialIncomeCubeTTM,
    FinancialIncomeCubeTTMPerShareFactor,
)

def _eval_fallback(self, ctx):
    """默认 evaluate。"""
    from ..compute_fallback_factor import _evaluate_via_compute
    return _evaluate_via_compute(self, ctx)

_NS = "fr"

# ============================================================================
# 内部辅助函数
# ============================================================================


def _normalize_income(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    key = (_NS, _df_key(df), len(df))
    cached = _norm_income_cache.get(key)
    if cached is not None:
        return cached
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
        "销售费用": "sale_expense",
        "管理费用": "admin_expense",
        "财务费用": "financial_expense",
        "资产减值损失": "asset_impairment_loss",
        "所得税费用": "income_tax_expense",
        "利息支出": "interest_expense",
        "每股收益": "eps",
        "扣除非经常性损益后的净利润": "adjusted_net_profit",
        "营业外收入": "non_operating_income",
        "营业外支出": "non_operating_expense",
        "利息净支出": "net_interest_expense",
    }
    for old, new in field_map.items():
        if old in df.columns and new not in df.columns:
            df[new] = pd.to_numeric(df[old], errors="coerce")
    result = df.sort_index()
    _norm_income_cache[key] = result
    return result


def _normalize_balance(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    key = (_NS, _df_key(df), len(df))
    cached = _norm_balance_cache.get(key)
    if cached is not None:
        return cached
    df = df.copy()
    field_map = {
        "资产总计": "total_assets",
        "负债合计": "total_liabilities",
        "股东权益": "total_equity",
        "股东权益合计": "total_equity",
        "所有者权益合计": "total_equity",
        "归属于母公司股东权益合计": "equity_parent",
        "归属于母公司股东的权益": "equity_parent",
        "流动资产合计": "current_assets",
        "流动资产": "current_assets",
        "流动负债合计": "current_liabilities",
        "流动负债": "current_liabilities",
        "存货": "inventory",
        "应收账款": "accounts_receivable",
        "应付账款": "accounts_payable",
        "应收票据": "notes_receivable",
        "应付票据": "notes_payable",
        "预收账款": "advance_receipts",
        "合同负债": "contract_liability",
        "非流动负债合计": "non_current_liabilities",
        "非流动负债": "non_current_liabilities",
        "非流动资产合计": "non_current_assets",
        "预付账款": "prepayments",
        "长期借款": "long_term_debt",
        "应付债券": "bonds_payable",
        "货币资金": "cash_equivalents",
        "固定资产": "fixed_assets",
        "总股本": "total_shares",
        "资本公积金": "capital_reserve",
        "盈余公积金": "surplus_reserve",
        "未分配利润": "undistributed_profit",
        "应付职工薪酬": "employee_payable",
        "应交税费": "tax_payable",
    }
    for old, new in field_map.items():
        if old in df.columns and new not in df.columns:
            df[new] = pd.to_numeric(df[old], errors="coerce")
    result = df.sort_index()
    _norm_balance_cache[key] = result
    return result


def _normalize_cashflow(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    key = (_NS, _df_key(df), len(df))
    cached = _norm_cashflow_cache.get(key)
    if cached is not None:
        return cached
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
        if old in df.columns and new not in df.columns:
            df[new] = pd.to_numeric(df[old], errors="coerce")
    result = df.sort_index()
    _norm_cashflow_cache[key] = result
    return result


def _get_financial_data(symbol: str, end_date: str, data_source) -> tuple:
    income = data_source.get_financial(symbol, table="income", period="quarterly")
    income = (
        _normalize_income(income)
        if income is not None and not income.empty
        else pd.DataFrame()
    )

    balance = data_source.get_financial(symbol, table="balance", period="quarterly")
    balance = (
        _normalize_balance(balance)
        if balance is not None and not balance.empty
        else pd.DataFrame()
    )

    cashflow = data_source.get_financial(symbol, table="cashflow", period="quarterly")
    cashflow = (
        _normalize_cashflow(cashflow)
        if cashflow is not None and not cashflow.empty
        else pd.DataFrame()
    )

    return income, balance, cashflow


def _get_col(df: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    return _cached_col(df, candidates, "fr")


def _get_revenue(income: pd.DataFrame) -> pd.Series | None:
    return _get_col(
        income, ["operating_revenue", "total_revenue", "营业收入", "营业总收入"]
    )


def _get_total_shares(income: pd.DataFrame, balance: pd.DataFrame) -> pd.Series | None:
    col = _get_col(income, ["total_shares", "总股本", "期末总股本"])
    if col is not None and col.notna().any():
        return col
    col = _get_col(balance, ["total_shares", "总股本", "期末总股本"])
    if col is not None and col.notna().any():
        return col
    return None


def _calc_yoy(series: pd.Series) -> pd.Series:
    if series is None or series.empty:
        return pd.Series(dtype=float)
    return safe_divide(series - series.shift(4), series.shift(4).abs())


def _apply_filter(
    result: pd.Series, end_date: str | None = None, **kwargs
) -> pd.Series:
    if result.empty:
        return result
    if end_date:
        result = result[result.index <= pd.Timestamp(end_date)]
    count = kwargs.get("count")
    if count is not None and count > 0:
        result = result.tail(count)
    return result


# ============================================================================
# Factor 1: 营业利润/营业总收入  → FinancialCubePanelYieldFactor
# ============================================================================


@FactorRegistry.register(
    "operating_profit_to_operating_revenue",
    aliases=["营业利润/营业总收入"],
)
class OperatingProfitToOperatingRevenueFactor(FinancialCubePanelYieldFactor):
    _num_field = "income_operating_profit"
    _den_field = "income_operating_revenue"
    name = "operating_profit_to_operating_revenue"
    category = "financial"
    description = "营业利润/营业总收入 = 营业利润 / 营业总收入"
    detail = (
        "数据来源：利润表（income）\n"
        "构造/计算方法：营业利润 / 营业总收入\n"
        "经济含义：衡量企业主营业务盈利能力，反映核心业务的利润产出效率\n"
        "符号处理/解读：比值越高，表明主营业务盈利能力越强；负值表示主营业务亏损\n"
        "缺失处理：分子或分母为空时返回空序列\n"
        "使用场景/局限：适用于评估主业盈利能力，但需结合行业特性对比分析\n"
        "批量路径：财务立方体列 income_operating_profit / income_operating_revenue。"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income, _, _ = _get_financial_data(symbol, end_date, self.data_source)
        if income.empty:
            return pd.Series(dtype=float)

        op = _get_col(income, ["operating_profit", "营业利润"])
        rev = _get_revenue(income)
        if op is None or rev is None:
            return pd.Series(dtype=float)

        common_idx = op.index.intersection(rev.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(op.loc[common_idx], rev.loc[common_idx])
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 2: 营业利润/利润总额  → FinancialCubePanelYieldFactor
# ============================================================================


@FactorRegistry.register(
    "operating_profit_to_total_profit",
    aliases=["营业利润/利润总额"],
)
class OperatingProfitToTotalProfitFactor(FinancialCubePanelYieldFactor):
    _num_field = "income_operating_profit"
    _den_field = "income_total_profit"
    name = "operating_profit_to_total_profit"
    category = "financial"
    description = "营业利润/利润总额 = 营业利润 / 利润总额"
    detail = (
        "数据来源：利润表（income）\n"
        "构造/计算方法：营业利润 / 利润总额\n"
        "经济含义：衡量营业利润在利润总额中的占比，反映企业盈利结构的健康度\n"
        "符号处理/解读：比值接近1表明盈利主要来自主营业务；比值低可能表明依赖非营业损益\n"
        "缺失处理：分子或分母为空时返回空序列\n"
        "使用场景/局限：用于判断盈利质量，值过低需关注非经常损益来源\n"
        "批量路径：财务立方体列 income_operating_profit / income_total_profit。"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income, _, _ = _get_financial_data(symbol, end_date, self.data_source)
        if income.empty:
            return pd.Series(dtype=float)

        op = _get_col(income, ["operating_profit", "营业利润"])
        tp = _get_col(income, ["total_profit", "利润总额"])
        if op is None or tp is None:
            return pd.Series(dtype=float)

        common_idx = op.index.intersection(tp.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(op.loc[common_idx], tp.loc[common_idx])
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 3: 营业总收入/总股本  → FinancialCubePassthroughPerShareFactor
# ============================================================================


@FactorRegistry.register(
    "total_operating_revenue_per_share",
    aliases=["营业总收入/总股本"],
)
class TotalOperatingRevenuePerShareFactor(FinancialCubePassthroughPerShareFactor):
    _financial_field = "income_operating_revenue"
    name = "total_operating_revenue_per_share"
    category = "financial"
    description = "营业总收入/总股本 = 营业总收入 / 总股本"
    detail = (
        "数据来源：利润表（income）、资产负债表（balance）\n"
        "构造/计算方法：营业总收入 / 总股本\n"
        "经济含义：衡量每股对应的营业收入规模，反映公司业务规模\n"
        "符号处理/解读：数值越高，每股营业收入越大\n"
        "缺失处理：分子或分母为空时返回空序列\n"
        "使用场景/局限：需结合每股收益综合评估，避免因股本变动导致失真\n"
        "批量路径：财务立方体列 income_operating_revenue / income_total_shares。"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income, balance, _ = _get_financial_data(symbol, end_date, self.data_source)
        if income.empty:
            return pd.Series(dtype=float)

        rev = _get_revenue(income)
        shares = _get_total_shares(income, balance)
        if rev is None or shares is None:
            return pd.Series(dtype=float)

        common_idx = rev.index.intersection(shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(rev.loc[common_idx], shares.loc[common_idx])
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 4: 营业总收入TTM/总股本  → FinancialIncomeCubeTTMPerShareFactor
# ============================================================================


@FactorRegistry.register(
    "total_operating_revenue_per_share_ttm",
    aliases=["营业总收入TTM/总股本"],
)
class TotalOperatingRevenuePerShareTTMFactor(FinancialIncomeCubeTTMPerShareFactor):
    _income_suffix = "operating_revenue"
    name = "total_operating_revenue_per_share_ttm"
    category = "financial"
    description = "营业总收入TTM/总股本 = 营业总收入TTM / 总股本"
    detail = (
        "数据来源：利润表（income）、资产负债表（balance）\n"
        "构造/计算方法：营业总收入TTM（近4季度累计）/ 总股本\n"
        "经济含义：剔除季节性影响后的每股营业收入，更准确反映业务规模\n"
        "符号处理/解读：数值越高，每股营收规模越大\n"
        "缺失处理：分子或分母为空时返回空序列\n"
        "使用场景/局限：相比单季数据更稳定，但需注意股本变动影响\n"
        "批量路径：财务立方体列 income_operating_revenue → TTM / income_total_shares。"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income, balance, _ = _get_financial_data(symbol, end_date, self.data_source)
        if income.empty:
            return pd.Series(dtype=float)

        rev = _get_revenue(income)
        shares = _get_total_shares(income, balance)
        if rev is None or shares is None:
            return pd.Series(dtype=float)

        rev_ttm = _cached_ttm(rev, "fr")
        common_idx = rev_ttm.index.intersection(shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(rev_ttm.loc[common_idx], shares.loc[common_idx])
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 5: 营业总成本TTM  → FinancialIncomeCubeTTM
# ============================================================================


@FactorRegistry.register(
    "total_operating_cost_ttm",
    aliases=["营业总成本TTM"],
)
class TotalOperatingCostTTMFactor(FinancialIncomeCubeTTM):
    _income_suffix = "operating_cost"
    name = "total_operating_cost_ttm"
    category = "financial"
    description = "营业总成本TTM = 最近4个季度营业成本之和"
    detail = (
        "数据来源：利润表（income）\n"
        "构造/计算方法：近4个季度营业成本之和（TTM）\n"
        "经济含义：反映企业最近一年的运营成本总规模\n"
        "符号处理/解读：与收入对比可评估成本控制能力；绝对值大小反映运营规模\n"
        "缺失处理：成本数据为空时返回空序列\n"
        "使用场景/局限：适合纵向成本趋势分析，行业间不可直接对比\n"
        "批量路径：财务立方体列 income_operating_cost → TTM。"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income, _, _ = _get_financial_data(symbol, end_date, self.data_source)
        if income.empty:
            return pd.Series(dtype=float)

        cost = _get_col(income, ["operating_cost", "营业成本"])
        if cost is None:
            return pd.Series(dtype=float)

        result = _cached_ttm(cost, "fr")
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 6: 营业成本/营业总收入  → FinancialCubePanelYieldFactor
# ============================================================================


@FactorRegistry.register(
    "operating_cost_to_operating_revenue_ratio",
    aliases=["营业成本/营业总收入"],
)
class OperatingCostToOperatingRevenueRatioFactor(FinancialCubePanelYieldFactor):
    _num_field = "income_operating_cost"
    _den_field = "income_operating_revenue"
    name = "operating_cost_to_operating_revenue_ratio"
    category = "financial"
    description = "营业成本/营业总收入 = 营业成本 / 营业总收入"
    detail = (
        "数据来源：利润表（income）\n"
        "构造/计算方法：营业成本 / 营业总收入\n"
        "经济含义：衡量收入中用于覆盖成本的比例，反映成本控制能力\n"
        "符号处理/解读：比值越低，盈利能力空间越大；高于1表示亏损\n"
        "缺失处理：分子或分母为空时返回空序列\n"
        "使用场景/局限：需结合行业平均水平对比，不同行业差异较大\n"
        "批量路径：财务立方体列 income_operating_cost / income_operating_revenue。"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income, _, _ = _get_financial_data(symbol, end_date, self.data_source)
        if income.empty:
            return pd.Series(dtype=float)

        cost = _get_col(income, ["operating_cost", "营业成本"])
        rev = _get_revenue(income)
        if cost is None or rev is None:
            return pd.Series(dtype=float)

        common_idx = cost.index.intersection(rev.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(cost.loc[common_idx], rev.loc[common_idx])
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 7: 净利润TTM/营业总收入TTM  ← 复杂，保留 _eval_fallback
# ============================================================================


@FactorRegistry.register(
    "net_profit_to_total_operate_revenue_ttm",
    aliases=["净利润TTM/营业总收入TTM"],
)
class NetProfitToTotalOperateRevenueTTMFactor(Factor):
    evaluate = _eval_fallback
    name = "net_profit_to_total_operate_revenue_ttm"
    category = "financial"
    description = "净利润TTM/营业总收入TTM = 净利润TTM / 营业总收入TTM"
    detail = (
        "数据来源：利润表（income）\n"
        "构造/计算方法：净利润TTM / 营业总收入TTM\n"
        "经济含义：剔除季节性后的净利率，反映核心盈利能力\n"
        "符号处理/解读：正值表示盈利，负值表示亏损；越高盈利能力越强\n"
        "缺失处理：分子或分母为空时返回空序列\n"
        "使用场景/局限：适合纵向趋势分析，跨行业对比需谨慎"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income, _, _ = _get_financial_data(symbol, end_date, self.data_source)
        if income.empty:
            return pd.Series(dtype=float)

        np_col = _get_col(income, ["net_profit", "净利润"])
        rev = _get_revenue(income)
        if np_col is None or rev is None:
            return pd.Series(dtype=float)

        np_ttm = _cached_ttm(np_col, "fr")
        rev_ttm = _cached_ttm(rev, "fr")
        common_idx = np_ttm.index.intersection(rev_ttm.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(np_ttm.loc[common_idx], rev_ttm.loc[common_idx])
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 8: 利润总额/营业总成本  → FinancialCubePanelYieldFactor
# ============================================================================


@FactorRegistry.register(
    "total_profit_to_cost_ratio",
    aliases=["利润总额/营业总成本"],
)
class TotalProfitToCostRatioFactor(FinancialCubePanelYieldFactor):
    _num_field = "income_total_profit"
    _den_field = "income_operating_cost"
    name = "total_profit_to_cost_ratio"
    category = "financial"
    description = "利润总额/营业总成本 = 利润总额 / 营业成本"
    detail = (
        "数据来源：利润表（income）\n"
        "构造/计算方法：利润总额 / 营业成本\n"
        "经济含义：衡量成本投入产出比，反映盈利效率\n"
        "符号处理/解读：高于1表示盈利，低于1表示亏损；越高效率越好\n"
        "缺失处理：分子或分母为空时返回空序列\n"
        "使用场景/局限：需结合行业平均对比，成本结构差异会影响比值\n"
        "批量路径：财务立方体列 income_total_profit / income_operating_cost。"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income, _, _ = _get_financial_data(symbol, end_date, self.data_source)
        if income.empty:
            return pd.Series(dtype=float)

        tp = _get_col(income, ["total_profit", "利润总额"])
        cost = _get_col(income, ["operating_cost", "营业成本"])
        if tp is None or cost is None:
            return pd.Series(dtype=float)

        common_idx = tp.index.intersection(cost.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(tp.loc[common_idx], cost.loc[common_idx])
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 9: 营业收入TTM/总市值  ← 需valuation data，保留 _eval_fallback
# ============================================================================


@FactorRegistry.register(
    "sales_to_price_ratio",
    aliases=["营业收入TTM/总市值"],
)
class SalesToPriceRatioFactor(Factor):
    evaluate = _eval_fallback
    name = "sales_to_price_ratio"
    category = "financial"
    description = "营业收入TTM/总市值 = 营业收入TTM / 总市值"
    detail = (
        "数据来源：利润表（income）、估值数据（valuation）\n"
        "构造/计算方法：营业收入TTM / 总市值\n"
        "经济含义：市销率倒数，衡量每单位市值对应的收入规模\n"
        "符号处理/解读：比值越高，相对估值越低；适合成长股估值比较\n"
        "缺失处理：分子或分母为空时返回空序列\n"
        "使用场景/局限：总市值波动较大，静态比值可能失真；适合行业内部对比"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income, _, _ = _get_financial_data(symbol, end_date, self.data_source)
        if income.empty:
            return pd.Series(dtype=float)

        rev = _get_revenue(income)
        if rev is None:
            return pd.Series(dtype=float)

        valuation = self.data_source.get_valuation(symbol, end_date=end_date)
        if valuation.empty:
            return pd.Series(dtype=float)

        market_cap = _get_col(valuation, ["market_cap", "总市值", "市值"])
        if market_cap is None:
            return pd.Series(dtype=float)

        rev_ttm = _cached_ttm(rev, "fr")
        common_idx = rev_ttm.index.intersection(market_cap.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(rev_ttm.loc[common_idx], market_cap.loc[common_idx])
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 10: 总资产增长率 (同比)  ← 资产负债表，需季度shift，保留 _eval_fallback
# ============================================================================


@FactorRegistry.register(
    "total_asset_growth_rate",
    aliases=["总资产增长率"],
)
class TotalAssetGrowthRateFactor(Factor):
    evaluate = _eval_fallback
    name = "total_asset_growth_rate"
    category = "financial"
    description = (
        "总资产增长率(同比) = (本期总资产 - 去年同期总资产) / |去年同期总资产|"
    )
    detail = (
        "数据来源：资产负债表（balance）\n"
        "构造/计算方法：(本期总资产 - 去年同期总资产) / |去年同期总资产|\n"
        "经济含义：反映企业资产规模扩张速度，衡量成长性\n"
        "符号处理/解读：正值为资产扩张，负值为收缩；高增长可能预示扩张或并购\n"
        "缺失处理：数据为空时返回空序列\n"
        "使用场景/局限：过高增长可能带来整合风险；金融类公司需谨慎使用"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        _, balance, _ = _get_financial_data(symbol, end_date, self.data_source)
        if balance.empty:
            return pd.Series(dtype=float)

        ta = _get_col(balance, ["total_assets", "资产总计"])
        if ta is None:
            return pd.Series(dtype=float)

        result = _calc_yoy(ta)
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 11: 营业利润增长率 (同比)  → FinancialCubeYoYGrowthFactor
# ============================================================================


@FactorRegistry.register(
    "operating_profit_growth_rate",
    aliases=["营业利润增长率"],
)
class OperatingProfitGrowthRateFactor(FinancialCubeYoYGrowthFactor):
    _financial_field = "income_operating_profit"
    _multiply_100 = False
    name = "operating_profit_growth_rate"
    category = "financial"
    description = (
        "营业利润增长率(同比) = (本期营业利润 - 去年同期营业利润) / |去年同期营业利润|"
    )
    detail = (
        "数据来源：利润表（income）\n"
        "构造/计算方法：(本期营业利润 - 去年同期营业利润) / |去年同期营业利润|\n"
        "经济含义：反映主营业务盈利能力的变化趋势\n"
        "符号处理/解读：正值为增长，负值为下降；高增长表明盈利改善\n"
        "缺失处理：数据为空时返回空序列；去年同期为0时用绝对值处理\n"
        "使用场景/局限：适合成长股筛选，但需注意基数效应导致的波动\n"
        "批量路径：财务立方体列 income_operating_profit → TTM → YoY。"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income, _, _ = _get_financial_data(symbol, end_date, self.data_source)
        if income.empty:
            return pd.Series(dtype=float)

        op = _get_col(income, ["operating_profit", "营业利润"])
        if op is None:
            return pd.Series(dtype=float)

        result = _calc_yoy(op)
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 12: 营收增长率 (同比)  → FinancialCubeYoYGrowthFactor
# ============================================================================


@FactorRegistry.register(
    "sales_growth",
    aliases=["营收增长率"],
)
class SalesGrowthFactor(FinancialCubeYoYGrowthFactor):
    _financial_field = "income_operating_revenue"
    _multiply_100 = False
    name = "sales_growth"
    category = "financial"
    description = (
        "营收增长率(同比) = (本期营业收入 - 去年同期营业收入) / |去年同期营业收入|"
    )
    detail = (
        "数据来源：利润表（income）\n"
        "构造/计算方法：(本期营业收入 - 去年同期营业收入) / |去年同期营业收入|\n"
        "经济含义：反映收入规模的变化趋势，衡量企业成长性\n"
        "符号处理/解读：正值为收入增长，负值为下降；高增长表明市场扩张\n"
        "缺失处理：数据为空时返回空序列\n"
        "使用场景/局限：适合成长股筛选，但需注意季节性和基数效应\n"
        "批量路径：财务立方体列 income_operating_revenue → TTM → YoY。"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income, _, _ = _get_financial_data(symbol, end_date, self.data_source)
        if income.empty:
            return pd.Series(dtype=float)

        rev = _get_revenue(income)
        if rev is None:
            return pd.Series(dtype=float)

        result = _calc_yoy(rev)
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 13: 非流动资产/总资产  → FinancialCubePanelYieldFactor
# ============================================================================


@FactorRegistry.register(
    "non_current_asset_ratio",
    aliases=["非流动资产/总资产"],
)
class NonCurrentAssetRatioFactor(FinancialCubePanelYieldFactor):
    _num_field = "non_current_assets"
    _den_field = "total_assets"
    name = "non_current_asset_ratio"
    category = "financial"
    description = "非流动资产/总资产 = 非流动资产 / 总资产"
    detail = (
        "数据来源：资产负债表（balance）\n"
        "构造/计算方法：非流动资产 / 总资产\n"
        "经济含义：反映企业资产结构中固定资产、长期投资等占比\n"
        "符号处理/解读：比值高表明资产较重（重资产行业）；低表明资产较轻（轻资产行业）\n"
        "缺失处理：分子或分母为空时返回空序列\n"
        "使用场景/局限：行业差异大，需行业对比；重资产公司折旧敏感\n"
        "批量路径：财务立方体列 non_current_assets / total_assets。"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        _, balance, _ = _get_financial_data(symbol, end_date, self.data_source)
        if balance.empty:
            return pd.Series(dtype=float)

        nca = _get_col(
            balance,
            [
                "non_current_assets",
                "总非流动资产合计",
                "非流动资产合计",
                "total_non_current_assets",
            ],
        )
        ta = _get_col(balance, ["total_assets", "资产总计"])
        if nca is None or ta is None:
            return pd.Series(dtype=float)

        common_idx = nca.index.intersection(ta.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(nca.loc[common_idx], ta.loc[common_idx])
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 14: 销售费用/营业总收入  → FinancialCubePanelYieldFactor
# ============================================================================


@FactorRegistry.register(
    "sale_expense_to_operating_revenue",
    aliases=["销售费用/营业总收入"],
)
class SaleExpenseToOperatingRevenueFactor(FinancialCubePanelYieldFactor):
    _num_field = "income_sale_expense"
    _den_field = "income_operating_revenue"
    name = "sale_expense_to_operating_revenue"
    category = "financial"
    description = "销售费用/营业总收入 = 销售费用 / 营业总收入"
    detail = (
        "数据来源：利润表（income）\n"
        "构造/计算方法：销售费用 / 营业总收入\n"
        "经济含义：衡量销售投入效率，反映营销成本占比\n"
        "符号处理/解读：比值越低表明销售效率越高；需结合收入增长综合判断\n"
        "缺失处理：分子或分母为空时返回空序列\n"
        "使用场景/局限：不同行业销售费用率差异大，适合行业内部对比\n"
        "批量路径：财务立方体列 income_sale_expense / income_operating_revenue。"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income, _, _ = _get_financial_data(symbol, end_date, self.data_source)
        if income.empty:
            return pd.Series(dtype=float)

        se = _get_col(income, ["sale_expense", "销售费用"])
        rev = _get_revenue(income)
        if se is None or rev is None:
            return pd.Series(dtype=float)

        common_idx = se.index.intersection(rev.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(se.loc[common_idx], rev.loc[common_idx])
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 15: 季均换手率 (60日均值)  → OHLCV custom evaluate
# ============================================================================


@FactorRegistry.register(
    "average_share_turnover_quarterly",
    aliases=["季均换手率"],
)
class AverageShareTurnoverQuarterlyFactor(Factor):
    name = "average_share_turnover_quarterly"
    category = "financial"
    description = "季均换手率 = 60日换手率均值"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "turnover_rate": ("ohlcv", "turnover_rate", "qfq"),
        "volume": ("ohlcv", "volume", "qfq"),
    }
    detail = (
        "数据来源：股票日线数据（stock_daily）\n"
        "构造/计算方法：60日换手率滚动均值\n"
        "经济含义：反映股票流动性活跃程度，衡量交易热度\n"
        "符号处理/解读：换手率高表明交易活跃；过低可能流动性不足\n"
        "缺失处理：数据不足60日返回空序列\n"
        "使用场景/局限：不适用于大盘股频繁发行赎回场景；结合市值综合判断"
    )

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        tr = ctx["turnover_rate"]
        tr_arr = np.asarray(tr, dtype=np.float64)
        if np.all(np.isnan(tr_arr)):
            vol = np.asarray(ctx["volume"], dtype=np.float64)
            return _rolling_mean(vol, ctx.group_labels, 60, 1).to_numpy(dtype=np.float32, copy=False)
        return _rolling_mean(tr_arr, ctx.group_labels, 60, 1).to_numpy(dtype=np.float32, copy=False)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 60, 300) if count else 300
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        if "turnover_rate" not in df.columns:
            return pd.Series(dtype=float)

        result = (
            df["turnover_rate"].astype(float).rolling(window=60, min_periods=60).mean()
        )
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        count = kwargs.get("count")
        fetch_count = max(count + 60, 300) if count else 300
        all_daily = self.data_source.get_stock_daily(
            symbols,
            end_date=end_date,
            count=fetch_count,
            adjust="qfq",
        )
        turnover_list = []
        for sym in symbols:
            df = all_daily.get(sym)
            if df is None or df.empty or "turnover_rate" not in df.columns:
                continue
            turnover_list.append(df["turnover_rate"].astype(float).rename(sym))
        if not turnover_list:
            return pd.DataFrame()
        turnover_df = pd.concat(turnover_list, axis=1, join="outer")
        result = turnover_df.rolling(window=60, min_periods=60).mean()
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        if count is not None and count > 0:
            result = result.tail(count)
        return result
