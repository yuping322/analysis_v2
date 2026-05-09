"""
质量因子模块 (Quality Style)
"""
from __future__ import annotations

import logging
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide, calc_ttm

logger = logging.getLogger(__name__)


def _calc_ttm(series: pd.Series) -> pd.Series:
    """计算TTM：使用核心工具类的去累计逻辑"""
    return calc_ttm(series)

def _calc_avg_q(series: pd.Series, window: int = 4) -> pd.Series:
    """计算AvgQ：过去4个季度平均"""
    if series is None or series.empty: return series
    return series.rolling(window=window, min_periods=window).mean()

def _apply_filter(result: pd.Series, end_date: Optional[str] = None, **kwargs) -> pd.Series:
    """应用 end_date 和 count 过滤"""
    if result.empty: return result
    if end_date:
        result = result[result.index <= pd.Timestamp(end_date)]
    count = kwargs.get("count")
    if count is not None and count > 0:
        result = result.tail(count)
    return result

def _get_col(df: pd.DataFrame, candidates: list[str]) -> Optional[pd.Series]:
    if df is None or df.empty: return None
    for col in candidates:
        if col in df.columns: return df[col].astype(float)
    return None

_KNOWN_INCOME_EN_COLS = {
    "total_revenue", "operating_revenue", "operating_profit", "net_profit",
    "total_profit", "operating_cost", "sale_expense", "admin_expense",
    "financial_expense", "interest_expense", "asset_impairment_loss",
    "income_tax_expense", "eps", "adjusted_net_profit",
    "net_profit_parent", "invest_income_associates",
    "net_operate_income", "operating_tax", "interest_income",
    "non_operating_income", "non_operating_expense", "diluted_eps",
    "fair_value_change_income", "invest_income", "operate_net_income",
    "total_shares",
}

_KNOWN_BALANCE_EN_COLS = {
    "total_assets", "total_liabilities", "total_equity",
    "current_assets", "current_liabilities", "inventory",
    "accounts_receivable", "accounts_payable",
    "long_term_debt", "fixed_assets", "cash_equivalents",
    "notes_payable", "notes_receivable", "advance_receipts",
    "contract_liability", "non_current_liabilities",
    "non_current_assets", "prepayments", "bonds_payable",
    "equity_parent", "capital_reserve", "surplus_reserve",
    "undistributed_profit", "total_shares",
}

def _normalize_income(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty: return pd.DataFrame()
    df = df.copy()
    field_map = {
        "净利润": "net_profit", "归属于母公司股东的净利润": "net_profit_parent",
        "净利润(归属母公司股东的净利润)": "net_profit_parent", "归母净利润": "net_profit_parent",
        "营业总收入": "total_revenue", "营业收入": "operating_revenue",
        "营业利润": "operating_profit", "营业成本": "operating_cost",
        "利润总额": "total_profit", "销售费用": "sale_expense",
        "管理费用": "admin_expense", "财务费用": "financial_expense",
        "利息支出": "interest_expense", "资产减值损失": "asset_impairment_loss",
        "所得税费用": "income_tax_expense", "每股收益": "eps",
        "扣除非经常性损益后的净利润": "adjusted_net_profit",
        "投资收益": "invest_income_associates",
        "营业净收益": "net_operate_income",
        "营业税金及附加": "operating_tax",
    }
    for old, new in field_map.items():
        if old in df.columns:
            mapped = pd.to_numeric(df[old], errors="coerce")
            if new in df.columns:
                df[new] = df[new].fillna(mapped)
            else:
                df[new] = mapped
    for col in _KNOWN_INCOME_EN_COLS:
        if col in df.columns and col not in df.columns.intersection(set(field_map.values())):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["interest_expense", "income_tax_expense", "sale_expense", "admin_expense",
                 "financial_expense", "non_operating_income", "non_operating_expense",
                 "asset_impairment_loss", "fair_value_change_income"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    return df.sort_index()

def _normalize_balance(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty: return pd.DataFrame()
    df = df.copy()
    field_map = {
        "资产总计": "total_assets", "负债合计": "total_liabilities",
        "股东权益合计": "total_equity", "流动资产合计": "current_assets",
        "流动负债合计": "current_liabilities",
        "存货": "inventory",
        "应收账款": "accounts_receivable", "应付账款": "accounts_payable",
        "长期借款": "long_term_debt", "固定资产": "fixed_assets",
        "货币资金": "cash_equivalents", "应付票据": "notes_payable",
        "应收票据": "notes_receivable", "预收账款": "advance_receipts",
        "合同负债": "contract_liability", "非流动负债合计": "non_current_liabilities",
        "非流动资产合计": "non_current_assets",
        "预付账款": "prepayments", "应付债券": "bonds_payable",
    }
    for old, new in field_map.items():
        if old in df.columns:
            mapped = pd.to_numeric(df[old], errors="coerce")
            if new in df.columns:
                df[new] = df[new].fillna(mapped)
            else:
                df[new] = mapped
    for col in _KNOWN_BALANCE_EN_COLS:
        if col in df.columns and col not in df.columns.intersection(set(field_map.values())):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_index()

_SQ_CASHFLOW_MAP = {
    "operating_cf": "net_operate_cash_flow",
    "investing_cf": "net_invest_cash_flow",
    "financing_cf": "net_financing_cash_flow",
    "goods_service_cash": "goods_service_cash",
}

def _normalize_cashflow(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty: return pd.DataFrame()
    df = df.copy()
    field_map = {
        "经营活动产生的现金流量净额": "net_operate_cash_flow",
        "销售商品、提供劳务收到的现金": "goods_service_cash"
    }
    for old, new in field_map.items():
        if old in df.columns: df[new] = pd.to_numeric(df[old], errors="coerce")
    for en_col, norm_col in _SQ_CASHFLOW_MAP.items():
        if en_col in df.columns and norm_col not in df.columns:
            df[norm_col] = pd.to_numeric(df[en_col], errors="coerce")
    return df.sort_index()

def _get_revenue(income: pd.DataFrame) -> Optional[pd.Series]:
    return _get_col(income, ["operating_revenue", "total_revenue", "营业收入", "营业总收入"])


@FactorRegistry.register(
    "ACCA",
    aliases=["ACCA", "现金流资产比和资产回报率之差"],
)
class ACCAFactor(FactorBase):
    name = "ACCA"
    category = "quality"
    description = "现金流资产比和资产回报率之差 = 现金流资产比 - 资产回报率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cfo_to_asset = FactorRegistry.get("net_operate_cash_flow_to_asset")
        roa = FactorRegistry.get("roa_ttm")

        if cfo_to_asset is None or roa is None:
            return pd.Series(dtype=float)

        cfa = cfo_to_asset.compute(symbol, end_date=end_date, **kwargs)
        roa_val = roa.compute(symbol, end_date=end_date, **kwargs)

        common_idx = cfa.index.intersection(roa_val.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = cfa.loc[common_idx] - roa_val.loc[common_idx]
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# 资产结构类 (37-45)
# ============================================================================

@FactorRegistry.register(
    "DEGM",
    aliases=["DEGM", "毛利率增长"],
)
class DEGMFactor(FactorBase):
    name = "DEGM"
    category = "quality"
    description = "毛利率增长率(DEGM) = (今年毛利率(TTM) / 去年毛利率(TTM)) - 1"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None or "operating_cost" not in income.columns:
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        common_idx = revenue.index.intersection(cost.index)
        if len(common_idx) < 8:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        cost = cost.loc[common_idx]

        ttm_revenue = _calc_ttm(revenue)
        ttm_cost = _calc_ttm(cost)
        gross_margin = safe_divide(ttm_revenue - ttm_cost, ttm_revenue)

        gross_margin_last_year = gross_margin.shift(4)
        # 处理近零毛利率情况，避免巨大值
        gm_ratio = safe_divide(gross_margin, gross_margin_last_year.replace(0, np.nan))
        result = gm_ratio - 1
        result = result.clip(lower=-10, upper=10)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "DEGM_8y",
    aliases=["DEGM_8y", "长期毛利率增长"],
)
class DEGM8YFactor(FactorBase):
    name = "DEGM_8y"
    category = "quality"
    description = "长期毛利率增长 = 过去8年(1+DEGM)的累乘 ^ (1/8) - 1"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        degm_factor = FactorRegistry.get("DEGM")
        if degm_factor is None:
            return pd.Series(dtype=float)

        sub_kwargs = {k: v for k, v in kwargs.items() if k != "count"}
        degm = degm_factor.compute(symbol, end_date=end_date, **sub_kwargs)
        if len(degm) < 8:
            return pd.Series(dtype=float)

        one_plus_degm = 1 + degm
        cumulative_product = one_plus_degm.rolling(window=8, min_periods=4).apply(lambda x: np.prod(x), raw=True)
        result = cumulative_product ** (1.0 / 8) - 1
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "DSRI",
    aliases=["DSRI", "应收账款指数"],
)
class DSRIFactor(FactorBase):
    name = "DSRI"
    category = "quality"
    description = "应收账款指数 = 本期应收账款占营业收入比例 / 上期应收账款占营业收入比例"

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

        ar_ratio = safe_divide(ar, revenue)
        ar_ratio_prev = ar_ratio.shift(4)
        result = safe_divide(ar_ratio, ar_ratio_prev)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "GMI",
    aliases=["GMI", "毛利率指数"],
)
class GMIFactor(FactorBase):
    name = "GMI"
    category = "quality"
    description = "毛利率指数 = 上期(年报)毛利率 / 本期(年报)毛利率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None or "operating_cost" not in income.columns:
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        common_idx = revenue.index.intersection(cost.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        cost = cost.loc[common_idx]

        gross_margin = safe_divide(revenue - cost, revenue)
        gross_margin_prev = gross_margin.shift(4)
        result = safe_divide(gross_margin_prev, gross_margin)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "LVGI",
    aliases=["LVGI", "财务杠杆指数"],
)
class LVGIFactor(FactorBase):
    name = "LVGI"
    category = "quality"
    description = "财务杠杆指数 = 本期(年报)资产负债率 / 上期(年报)资产负债率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)

        if balance.empty:
            return pd.Series(dtype=float)
        if "total_liabilities" not in balance.columns or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        total_liab = balance["total_liabilities"].astype(float)
        total_assets = balance["total_assets"].astype(float)

        dar = safe_divide(total_liab, total_assets)
        dar_prev = dar.shift(4)
        result = safe_divide(dar, dar_prev)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "MLEV",
    aliases=["MLEV"],
)
class MLEVFactor(FactorBase):
    name = "MLEV"
    category = "quality"
    description = "市场杠杆 = 非流动负债合计 / (非流动负债合计 + 总市值)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)

        if balance.empty:
            return pd.Series(dtype=float)

        non_current_liab = balance.get("non_current_liabilities", pd.Series(np.nan, index=balance.index)).astype(float)

        valuation = self.data_source.get_valuation(symbol)
        if valuation.empty or "market_cap" not in valuation.columns:
            return pd.Series(dtype=float)
        market_cap = valuation["market_cap"].astype(float)

        market_cap_aligned = market_cap.reindex(non_current_liab.index, method='ffill').astype(float)
        denominator = non_current_liab + market_cap_aligned
        result = safe_divide(non_current_liab, denominator)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register("OperatingCycle")
class OperatingCycleFactor(FactorBase):
    name = "OperatingCycle"
    category = "quality"
    description = "营业周期 = 应收账款周转天数 + 存货周转天数"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        ar_days_factor = FactorRegistry.get("account_receivable_turnover_days")
        inv_days_factor = FactorRegistry.get("inventory_turnover_days")
        if ar_days_factor is None or inv_days_factor is None:
            return pd.Series(dtype=float)

        ar_days = ar_days_factor.compute(symbol, end_date=end_date, **kwargs)
        inv_days = inv_days_factor.compute(symbol, end_date=end_date, **kwargs)

        if ar_days.empty and inv_days.empty:
            logger.debug("OperatingCycle: 两个上游因子均返回空, symbol=%s", symbol)
            return pd.Series(dtype=float)

        if ar_days.empty:
            logger.debug("OperatingCycle: account_receivable_turnover_days为空, 仅返回inventory_turnover_days, symbol=%s", symbol)
            return _apply_filter(inv_days, end_date, **kwargs)
        if inv_days.empty:
            logger.debug("OperatingCycle: inventory_turnover_days为空, 仅返回account_receivable_turnover_days, symbol=%s", symbol)
            return _apply_filter(ar_days, end_date, **kwargs)

        common_idx = ar_days.index.intersection(inv_days.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = ar_days.loc[common_idx] + inv_days.loc[common_idx]
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register("ROAEBITTTM")
class ROAEBITTTMFactor(FactorBase):
    name = "ROAEBITTTM"
    category = "quality"
    description = "总资产报酬率 = (利润总额(TTM) + 利息支出(TTM)) / 总资产在过去12个月的平均"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)
        if "total_profit" not in income.columns:
            return pd.Series(dtype=float)

        total_profit = income["total_profit"].astype(float)
        interest_exp = income.get("interest_expense", pd.Series(0.0, index=income.index)).astype(float)

        total_assets = balance.get("total_assets", pd.Series(np.nan, index=balance.index)).astype(float)

        common_idx = total_profit.index.intersection(interest_exp.index).intersection(total_assets.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        total_profit = total_profit.loc[common_idx]
        interest_exp = interest_exp.loc[common_idx]
        total_assets = total_assets.loc[common_idx]

        ttm_ebit = _calc_ttm(total_profit) + _calc_ttm(interest_exp)
        avg_assets = _calc_avg_q(total_assets)
        result = safe_divide(ttm_ebit, avg_assets)
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# 现金流类 (28-36)
# ============================================================================

@FactorRegistry.register(
    "SGAI",
    aliases=["SGAI", "销售管理费用指数"],
)
class SGAIFactor(FactorBase):
    name = "SGAI"
    category = "quality"
    description = "销售管理费用指数 = 本期销售管理费用占营业收入比例 / 上期销售管理费用占营业收入比例"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        sale_exp = income.get("sale_expense", pd.Series(0.0, index=income.index)).astype(float)
        admin_exp = income.get("admin_expense", pd.Series(0.0, index=income.index)).astype(float)

        sga = sale_exp + admin_exp
        common_idx = revenue.index.intersection(sga.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        sga = sga.loc[common_idx]

        sga_ratio = safe_divide(sga, revenue)
        sga_ratio_prev = sga_ratio.shift(4)
        result = safe_divide(sga_ratio, sga_ratio_prev)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "SGI",
    aliases=["SGI", "营业收入指数"],
)
class SGIFactor(FactorBase):
    name = "SGI"
    category = "quality"
    description = "营业收入指数 = 本期(年报)营业收入 / 上期(年报)营业收入"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        revenue_prev = revenue.shift(4)
        result = safe_divide(revenue, revenue_prev)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "account_receivable_turnover_days",
    aliases=["account_receivable_turnover_days", "应收账款周转天数"],
)
class AccountReceivableTurnoverDaysFactor(FactorBase):
    name = "account_receivable_turnover_days"
    category = "quality"
    description = "应收账款周转天数 = 360 / 应收账款周转率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        turnover_rate = FactorRegistry.get("account_receivable_turnover_rate")
        if turnover_rate is None:
            return pd.Series(dtype=float)
        rate = turnover_rate.compute(symbol, end_date=end_date, **kwargs)
        result = safe_divide(360, rate)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "account_receivable_turnover_rate",
    aliases=["account_receivable_turnover_rate"],
)
class AccountReceivableTurnoverRateFactor(FactorBase):
    name = "account_receivable_turnover_rate"
    category = "quality"
    description = "应收账款周转率 = TTM(营业收入) / AvgQ(应收账款+应收票据+预收账款, 4, 0)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        has_ar = "accounts_receivable" in balance.columns
        has_nr = "notes_receivable" in balance.columns
        has_adv = "advance_receipts" in balance.columns
        has_cl = "contract_liability" in balance.columns

        if not has_ar and not has_nr and not has_adv and not has_cl:
            logger.debug("account_receivable_turnover_rate: 无应收/预收相关字段, symbol=%s", symbol)
            return pd.Series(dtype=float)

        ar = balance["accounts_receivable"].astype(float) if has_ar else pd.Series(0.0, index=balance.index)
        nr = balance["notes_receivable"].astype(float) if has_nr else pd.Series(0.0, index=balance.index)
        adv = balance["advance_receipts"].astype(float) if has_adv else pd.Series(0.0, index=balance.index)
        cl = balance["contract_liability"].astype(float) if has_cl else pd.Series(0.0, index=balance.index)

        total_ar = ar + nr + adv + cl

        if (total_ar == 0).all():
            logger.debug("account_receivable_turnover_rate: 应收账款合计全为0, symbol=%s", symbol)
            return pd.Series(dtype=float)

        common_idx = revenue.index.intersection(total_ar.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        total_ar = total_ar.loc[common_idx]

        ttm_revenue = _calc_ttm(revenue)
        avg_ar = _calc_avg_q(total_ar)
        result = safe_divide(ttm_revenue, avg_ar)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "quality_accounts_payable_turnover_days",
    aliases=["quality_accounts_payable_turnover_days"],
)
class QualityAccountsPayableTurnoverDaysFactor(FactorBase):
    name = "quality_accounts_payable_turnover_days"
    category = "quality"
    description = "应付账款周转天数 = 360 / 应付账款周转率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        turnover_rate = FactorRegistry.get("accounts_payable_turnover_rate")
        if turnover_rate is None:
            return pd.Series(dtype=float)
        rate = turnover_rate.compute(symbol, end_date=end_date, **kwargs)
        result = safe_divide(360, rate)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "accounts_payable_turnover_rate",
    aliases=["accounts_payable_turnover_rate", "应付账款周转率"],
)
class AccountsPayableTurnoverRateFactor(FactorBase):
    name = "accounts_payable_turnover_rate"
    category = "quality"
    description = "应付账款周转率 = TTM(营业成本) / AvgQ(应付账款+应付票据+预付款项, 4, 0)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)
        if "operating_cost" not in income.columns:
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)

        has_ap = "accounts_payable" in balance.columns
        has_npay = "notes_payable" in balance.columns
        has_prep = "prepayments" in balance.columns

        if not has_ap and not has_npay and not has_prep:
            logger.debug("accounts_payable_turnover_rate: 无应付/预付相关字段, symbol=%s", symbol)
            return pd.Series(dtype=float)

        ap = balance["accounts_payable"].astype(float) if has_ap else pd.Series(0.0, index=balance.index)
        npay = balance["notes_payable"].astype(float) if has_npay else pd.Series(0.0, index=balance.index)
        prep = balance["prepayments"].astype(float) if has_prep else pd.Series(0.0, index=balance.index)

        total_ap = ap + npay + prep

        if (total_ap == 0).all():
            logger.debug("accounts_payable_turnover_rate: 应付账款合计全为0, symbol=%s", symbol)
            return pd.Series(dtype=float)

        common_idx = cost.index.intersection(total_ap.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        total_ap = total_ap.loc[common_idx]

        ttm_cost = _calc_ttm(cost)
        avg_ap = _calc_avg_q(total_ap)
        result = safe_divide(ttm_cost, avg_ap)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "adjusted_profit_to_total_profit",
    aliases=["adjusted_profit_to_total_profit"],
)
class AdjustedProfitToTotalProfitFactor(FactorBase):
    name = "adjusted_profit_to_total_profit"
    category = "quality"
    description = "扣除非经常损益后的净利润 / 利润总额"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "total_profit" not in income.columns:
            return pd.Series(dtype=float)

        total_profit = income["total_profit"].astype(float)
        adjusted_profit = income.get("adjusted_net_profit", pd.Series(np.nan, index=income.index)).astype(float)

        result = safe_divide(adjusted_profit, total_profit)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "admin_expense_rate",
    aliases=["admin_expense_rate", "管理费用与营业总收入之比"],
)
class AdminExpenseRateFactor(FactorBase):
    name = "admin_expense_rate"
    category = "quality"
    description = "管理费用与营业总收入之比 = 管理费用(TTM) / 营业总收入(TTM)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "admin_expense" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        admin_exp = income["admin_expense"].astype(float)
        common_idx = admin_exp.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        admin_exp = admin_exp.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_admin = _calc_ttm(admin_exp)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_admin, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "cash_rate_of_sales",
    aliases=["cash_rate_of_sales", "经营活动产生的现金流量净额与营业收入之比"],
)
class CashRateOfSalesFactor(FactorBase):
    name = "cash_rate_of_sales"
    category = "quality"
    description = "经营活动产生的现金流量净额与营业收入之比 = 经营活动现金流量净额(TTM) / 营业收入(TTM)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        cashflow = _normalize_cashflow(cashflow_raw)
        income = _normalize_income(income_raw)

        if cashflow.empty or income.empty:
            return pd.Series(dtype=float)
        if "net_operate_cash_flow" not in cashflow.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        nocf = cashflow["net_operate_cash_flow"].astype(float)

        common_idx = nocf.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        nocf = nocf.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_nocf = _calc_ttm(nocf)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_nocf, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "cash_to_current_liability",
    aliases=["cash_to_current_liability", "现金比率"],
)
class CashToCurrentLiabilityFactor(FactorBase):
    name = "cash_to_current_liability"
    category = "quality"
    description = "现金比率 = 期末现金及现金等价物余额 / 流动负债合计的12个月均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)

        if balance.empty:
            return pd.Series(dtype=float)
        if "current_liabilities" not in balance.columns:
            return pd.Series(dtype=float)

        cash_eq = balance.get("cash_equivalents", pd.Series(np.nan, index=balance.index)).astype(float)
        current_liab = balance["current_liabilities"].astype(float)

        common_idx = cash_eq.index.intersection(current_liab.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        cash_eq = cash_eq.loc[common_idx]
        current_liab = current_liab.loc[common_idx]

        avg_cl = _calc_avg_q(current_liab)
        result = safe_divide(cash_eq, avg_cl)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "cfo_to_ev",
    aliases=["cfo_to_ev", "经营活动产生的现金流量净额与企业价值之比TTM"],
)
class CFOToEVFactor(FactorBase):
    name = "cfo_to_ev"
    category = "quality"
    description = "经营活动产生的现金流量净额与企业价值之比TTM = 经营活动现金流量净额TTM / 企业价值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        cashflow = _normalize_cashflow(cashflow_raw)
        balance = _normalize_balance(balance_raw)

        if cashflow.empty or balance.empty:
            return pd.Series(dtype=float)
        if "net_operate_cash_flow" not in cashflow.columns:
            return pd.Series(dtype=float)

        nocf = cashflow["net_operate_cash_flow"].astype(float)

        total_liab = balance.get("total_liabilities", pd.Series(np.nan, index=balance.index)).astype(float)
        monetary = balance.get("monetary_fund", pd.Series(0.0, index=balance.index)).astype(float)

        valuation = self.data_source.get_valuation(symbol)
        if valuation.empty or "market_cap" not in valuation.columns:
            return pd.Series(dtype=float)
        market_cap = valuation["market_cap"].astype(float)

        common_idx = nocf.index.intersection(total_liab.index).intersection(monetary.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        nocf = nocf.loc[common_idx]
        total_liab = total_liab.loc[common_idx]
        monetary = monetary.loc[common_idx]

        ttm_nocf = _calc_ttm(nocf)

        market_cap_aligned = market_cap.reindex(common_idx).astype(float)
        ev = market_cap_aligned + total_liab - monetary

        result = safe_divide(ttm_nocf, ev)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "current_asset_turnover_rate",
    aliases=["current_asset_turnover_rate", "流动资产周转率TTM"],
)
class CurrentAssetTurnoverRateFactor(FactorBase):
    name = "current_asset_turnover_rate"
    category = "quality"
    description = "流动资产周转率TTM = 过去12个月营业收入 / 过去12个月平均流动资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None or "current_assets" not in balance.columns:
            return pd.Series(dtype=float)

        current_assets = balance["current_assets"].astype(float)
        common_idx = revenue.index.intersection(current_assets.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        current_assets = current_assets.loc[common_idx]

        ttm_revenue = _calc_ttm(revenue)
        avg_ca = _calc_avg_q(current_assets)
        result = safe_divide(ttm_revenue, avg_ca)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "current_ratio",
    aliases=["current_ratio", "流动比率"],
)
class CurrentRatioFactor(FactorBase):
    name = "current_ratio"
    category = "quality"
    description = "流动比率 = 流动资产 / 流动负债"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)
        if balance.empty:
            return pd.Series(dtype=float)

        if "current_assets" not in balance.columns or "current_liabilities" not in balance.columns:
            return pd.Series(dtype=float)

        ratio = safe_divide(
            balance["current_assets"].astype(float),
            balance["current_liabilities"].astype(float),
        )

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio

@FactorRegistry.register(
    "debt_to_asset_ratio",
    aliases=["debt_to_asset_ratio", "debt_to_asset", "债务总资产比"],
)
class DebtToAssetRatioQualityFactor(FactorBase):
    name = "debt_to_asset_ratio"
    category = "quality"
    description = "债务总资产比 = 负债合计 / 总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)

        if balance.empty or "total_liabilities" not in balance.columns or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        total_liab = balance["total_liabilities"].astype(float)
        total_assets = balance["total_assets"].astype(float)

        result = safe_divide(total_liab, total_assets)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "debt_to_equity_ratio",
    aliases=["debt_to_equity_ratio", "产权比率"],
)
class DebtToEquityRatioFactor(FactorBase):
    name = "debt_to_equity_ratio"
    category = "quality"
    description = "产权比率 = 总负债 / 总权益"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "total_liabilities" not in df.columns or "total_equity" not in df.columns:
            return pd.Series(dtype=float)

        ratio = safe_divide(df["total_liabilities"].astype(float), df["total_equity"].astype(float))

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio

@FactorRegistry.register(
    "debt_to_tangible_equity_ratio",
    aliases=["debt_to_tangible_equity_ratio", "有形净值债务率"],
)
class DebtToTangibleEquityRatioFactor(FactorBase):
    name = "debt_to_tangible_equity_ratio"
    category = "quality"
    description = "有形净值债务率 = 负债合计 / 有形净值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)

        if balance.empty or "total_liabilities" not in balance.columns:
            return pd.Series(dtype=float)

        total_liab = balance["total_liabilities"].astype(float)
        total_equity = balance.get("total_equity", pd.Series(np.nan, index=balance.index)).astype(float)
        intangible_assets = balance.get("intangible_assets", pd.Series(0.0, index=balance.index)).astype(float)
        goodwill = balance.get("goodwill", pd.Series(0.0, index=balance.index)).astype(float)

        tangible_equity = total_equity - intangible_assets - goodwill
        result = safe_divide(total_liab, tangible_equity)
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# 其他质量指标 (49-67)
# ============================================================================

@FactorRegistry.register(
    "equity_ratio",
    aliases=["equity_to_asset_ratio"],
)
class EquityToAssetRatioFactor(FactorBase):
    name = "equity_ratio"
    category = "quality"
    description = "权益资产比 = 所有者权益 / 总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "total_equity" not in df.columns or "total_assets" not in df.columns:
            return pd.Series(dtype=float)

        ratio = safe_divide(df["total_equity"].astype(float), df["total_assets"].astype(float))

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio

@FactorRegistry.register(
    "equity_to_fixed_asset_ratio",
    aliases=["equity_to_fixed_asset_ratio", "股东权益与固定资产比率"],
)
class EquityToFixedAssetRatioFactor(FactorBase):
    name = "equity_to_fixed_asset_ratio"
    category = "quality"
    description = "股东权益与固定资产比率 = 股东权益 / (固定资产+工程物资+在建工程)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)

        if balance.empty or "total_equity" not in balance.columns:
            return pd.Series(dtype=float)

        total_equity = balance["total_equity"].astype(float)
        fa = balance.get("fixed_assets", pd.Series(0.0, index=balance.index)).astype(float)
        em = balance.get("engineering_materials", pd.Series(0.0, index=balance.index)).astype(float)
        cip = balance.get("construction_in_progress", pd.Series(0.0, index=balance.index)).astype(float)

        fixed_total = fa + em + cip
        result = safe_divide(total_equity, fixed_total)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "equity_turnover_rate",
    aliases=["equity_turnover_rate", "股东权益周转率"],
)
class EquityTurnoverRateFactor(FactorBase):
    name = "equity_turnover_rate"
    category = "quality"
    description = "股东权益周转率 = 营业收入(ttm) / 股东权益"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None or "total_equity" not in balance.columns:
            return pd.Series(dtype=float)

        total_equity = balance["total_equity"].astype(float)
        common_idx = revenue.index.intersection(total_equity.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        total_equity = total_equity.loc[common_idx]

        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_revenue, total_equity)
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# 利润率类 (12-22)
# ============================================================================

@FactorRegistry.register(
    "financial_expense_rate",
    aliases=["financial_expense_rate", "财务费用与营业总收入之比"],
)
class FinancialExpenseRateFactor(FactorBase):
    name = "financial_expense_rate"
    category = "quality"
    description = "财务费用与营业总收入之比 = 财务费用(TTM) / 营业总收入(TTM)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "financial_expense" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        fin_exp = income["financial_expense"].astype(float)
        common_idx = fin_exp.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        fin_exp = fin_exp.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_fin = _calc_ttm(fin_exp)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_fin, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "financial_liability_ratio",
    aliases=["financial_liability_ratio"],
)
class FinancialLiabilityFactor(FactorBase):
    name = "financial_liability_ratio"
    category = "quality"
    description = "财务负债率 = (总负债 - 应付账款) / 总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "total_assets" not in df.columns:
            return pd.Series(dtype=float)

        total_assets = df["total_assets"].astype(float)
        total_liab = df.get("total_liabilities", pd.Series(np.nan, index=df.index)).astype(float)
        accounts_payable = df.get("accounts_payable", pd.Series(0.0, index=df.index)).astype(float)

        financial_liab = total_liab - accounts_payable
        ratio = safe_divide(financial_liab, total_assets)

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio

@FactorRegistry.register(
    "fixed_asset_ratio",
    aliases=["fixed_asset_ratio", "固定资产比率"],
)
class FixedAssetRatioFactor(FactorBase):
    name = "fixed_asset_ratio"
    category = "quality"
    description = "固定资产比率 = (固定资产 + 工程物资 + 在建工程) / 总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)

        if balance.empty or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        total_assets = balance["total_assets"].astype(float)
        fa = balance.get("fixed_assets", pd.Series(0.0, index=balance.index)).astype(float)
        em = balance.get("engineering_materials", pd.Series(0.0, index=balance.index)).astype(float)
        cip = balance.get("construction_in_progress", pd.Series(0.0, index=balance.index)).astype(float)

        fixed_total = fa + em + cip
        result = safe_divide(fixed_total, total_assets)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "fixed_assets_turnover_rate",
    aliases=["fixed_assets_turnover_rate", "固定资产周转率"],
)
class FixedAssetsTurnoverRateFactor(FactorBase):
    name = "fixed_assets_turnover_rate"
    category = "quality"
    description = "固定资产周转率 = 过去12个月营业收入 / 过去12个月平均(固定资产+工程物资+在建工程)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        fa = balance.get("fixed_assets", pd.Series(0.0, index=balance.index)).astype(float)
        em = balance.get("engineering_materials", pd.Series(0.0, index=balance.index)).astype(float)
        cip = balance.get("construction_in_progress", pd.Series(0.0, index=balance.index)).astype(float)

        fixed_total = fa + em + cip

        common_idx = revenue.index.intersection(fixed_total.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        fixed_total = fixed_total.loc[common_idx]

        ttm_revenue = _calc_ttm(revenue)
        avg_fixed = _calc_avg_q(fixed_total)
        result = safe_divide(ttm_revenue, avg_fixed)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "goods_service_cash_to_operating_revenue_ttm",
    aliases=["goods_service_cash_to_operating_revenue_ttm"],
)
class GoodsServiceCashToOperatingRevenueTTMFactor(FactorBase):
    name = "goods_service_cash_to_operating_revenue_ttm"
    category = "quality"
    description = "销售商品提供劳务收到的现金与营业收入之比"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        cashflow = _normalize_cashflow(cashflow_raw)
        income = _normalize_income(income_raw)

        if cashflow.empty or income.empty:
            return pd.Series(dtype=float)
        if "goods_service_cash" not in cashflow.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        gsc = cashflow["goods_service_cash"].astype(float)

        common_idx = gsc.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        gsc = gsc.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_gsc = _calc_ttm(gsc)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_gsc, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "gross_income_ratio_ttm",
    aliases=["销售毛利率TTM"],
)
class GrossIncomeRatioTTMQualityFactor(FactorBase):
    name = "gross_income_ratio_ttm"
    category = "quality"
    description = "销售毛利率TTM = (营业收入(TTM) - 营业成本(TTM)) / 营业收入(TTM)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None or "operating_cost" not in income.columns:
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        common_idx = revenue.index.intersection(cost.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        cost = cost.loc[common_idx]

        ttm_revenue = _calc_ttm(revenue)
        ttm_cost = _calc_ttm(cost)
        result = safe_divide(ttm_revenue - ttm_cost, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "intangible_asset_ratio",
    aliases=["intangible_asset_ratio", "无形资产比率"],
)
class IntangibleAssetRatioFactor(FactorBase):
    name = "intangible_asset_ratio"
    category = "quality"
    description = "无形资产比率 = (无形资产 + 研发支出 + 商誉) / 总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = _normalize_balance(balance_raw)
        income = _normalize_income(income_raw)

        if balance.empty or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        total_assets = balance["total_assets"].astype(float)
        ia = balance.get("intangible_assets", pd.Series(0.0, index=balance.index)).astype(float)
        gw = balance.get("goodwill", pd.Series(0.0, index=balance.index)).astype(float)

        rd = pd.Series(0.0, index=balance.index)
        if not income.empty and "rd_expense" in income.columns:
            rd = income["rd_expense"].astype(float).reindex(balance.index).fillna(0.0)

        intangible_total = ia + gw + rd
        result = safe_divide(intangible_total, total_assets)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "inventory_turnover_days",
    aliases=["inventory_turnover_days"],
)
class InventoryTurnoverDaysFactor(FactorBase):
    name = "inventory_turnover_days"
    category = "quality"
    description = "存货周转天数 = 360 / 存货周转率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        turnover_rate = FactorRegistry.get("inventory_turnover_rate")
        if turnover_rate is None:
            return pd.Series(dtype=float)
        rate = turnover_rate.compute(symbol, end_date=end_date, **kwargs)
        result = safe_divide(360, rate)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "inventory_turnover_rate",
    aliases=["inventory_turnover_rate"],
)
class InventoryTurnoverRateFactor(FactorBase):
    name = "inventory_turnover_rate"
    category = "quality"
    description = "存货周转率 = 营业成本(TTM) / 存货"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)
        if "operating_cost" not in income.columns or "inventory" not in balance.columns:
            logger.debug("inventory_turnover_rate: 缺少operating_cost或inventory字段, symbol=%s", symbol)
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        inventory = balance["inventory"].astype(float)

        common_idx = cost.index.intersection(inventory.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        inventory = inventory.loc[common_idx]

        ttm_cost = _calc_ttm(cost)
        result = safe_divide(ttm_cost, inventory)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "invest_income_associates_to_total_profit",
    aliases=["invest_income_associates_to_total_profit"],
)
class InvestIncomeAssociatesToTotalProfitFactor(FactorBase):
    name = "invest_income_associates_to_total_profit"
    category = "quality"
    description = "对联营和合营公司投资收益 / 利润总额"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "total_profit" not in income.columns:
            return pd.Series(dtype=float)

        total_profit = income["total_profit"].astype(float)
        invest_income = income.get("invest_income_associates", pd.Series(np.nan, index=income.index)).astype(float)

        result = safe_divide(invest_income, total_profit)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "leverage_quality",
    aliases=["leverage_quality", "杠杆率"],
)
class LeverageQualityFactor(FactorBase):
    name = "leverage_quality"
    category = "quality"
    description = "杠杆率 = 总资产 / 净资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "total_assets" not in df.columns or "total_equity" not in df.columns:
            return pd.Series(dtype=float)

        ratio = safe_divide(df["total_assets"].astype(float), df["total_equity"].astype(float))

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio

@FactorRegistry.register("liquidity")
class LiquidityFactor(FactorBase):
    name = "liquidity"
    category = "quality"
    description = "流动性 (同流动比率)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        factor = FactorRegistry.get("current_ratio")
        if factor is None:
            return pd.Series(dtype=float)
        return factor.compute(symbol, end_date=end_date, **kwargs)

@FactorRegistry.register(
    "long_debt_to_asset_ratio",
    aliases=["long_debt_to_asset_ratio", "长期借款与资产总计之比"],
)
class LongDebtToAssetRatioFactor(FactorBase):
    name = "long_debt_to_asset_ratio"
    category = "quality"
    description = "长期借款与资产总计之比 = 长期借款 / 总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)

        if balance.empty or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        total_assets = balance["total_assets"].astype(float)
        long_term_debt = balance.get("long_term_debt", pd.Series(np.nan, index=balance.index)).astype(float)

        result = safe_divide(long_term_debt, total_assets)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "long_debt_to_working_capital_ratio",
    aliases=["long_debt_to_working_capital_ratio", "长期负债与营运资金比率"],
)
class LongDebtToWorkingCapitalRatioFactor(FactorBase):
    name = "long_debt_to_working_capital_ratio"
    category = "quality"
    description = "长期负债与营运资金比率 = 非流动负债合计 / (流动资产合计 - 流动负债合计)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)

        if balance.empty:
            return pd.Series(dtype=float)
        if "current_assets" not in balance.columns or "current_liabilities" not in balance.columns:
            return pd.Series(dtype=float)

        current_assets = balance["current_assets"].astype(float)
        current_liabilities = balance["current_liabilities"].astype(float)
        non_current_liab = balance.get("non_current_liabilities", pd.Series(np.nan, index=balance.index)).astype(float)

        working_capital = current_assets - current_liabilities
        result = safe_divide(non_current_liab, working_capital)
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# 杠杆类 (46-48)
# ============================================================================

@FactorRegistry.register(
    "long_term_debt_ratio",
    aliases=["long_term_debt_to_asset_ratio"],
)
class LongTermDebtRatioFactor(FactorBase):
    name = "long_term_debt_ratio"
    category = "quality"
    description = "长期负债率 = 长期负债 / 总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "total_assets" not in df.columns:
            return pd.Series(dtype=float)

        total_assets = df["total_assets"].astype(float)

        long_term_debt = df.get("long_term_debt")
        if long_term_debt is None:
            total_liab = df.get("total_liabilities", pd.Series(np.nan, index=df.index))
            current_liab = df.get("current_liabilities", pd.Series(0.0, index=df.index))
            long_term_debt = total_liab.astype(float) - current_liab.astype(float)
        else:
            long_term_debt = long_term_debt.astype(float)

        ratio = safe_divide(long_term_debt, total_assets)

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio

@FactorRegistry.register(
    "long_term_debt_to_asset_ratio",
    aliases=["long_term_debt_to_asset_ratio"],
)
class LongTermDebtToAssetRatioQualityFactor(FactorBase):
    name = "long_term_debt_to_asset_ratio"
    category = "quality"
    description = "长期负债与资产总计之比 = 非流动负债合计 / 总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)

        if balance.empty or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        total_assets = balance["total_assets"].astype(float)
        non_current_liab = balance.get("non_current_liabilities", pd.Series(np.nan, index=balance.index)).astype(float)

        result = safe_divide(non_current_liab, total_assets)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "margin_stability",
    aliases=["margin_stability", "盈利能力稳定性"],
)
class MarginStabilityFactor(FactorBase):
    name = "margin_stability"
    category = "quality"
    description = "盈利能力稳定性 = mean(GM) / std(GM); GM为过去8年毛利率ttm"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None or "operating_cost" not in income.columns:
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        common_idx = revenue.index.intersection(cost.index)
        if len(common_idx) < 8:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        cost = cost.loc[common_idx]

        ttm_revenue = _calc_ttm(revenue)
        ttm_cost = _calc_ttm(cost)
        gm = safe_divide(ttm_revenue - ttm_cost, ttm_revenue)

        mean_gm = gm.rolling(window=32, min_periods=16).mean()
        std_gm = gm.rolling(window=32, min_periods=16).std()
        result = safe_divide(mean_gm, std_gm)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "maximum_margin",
    aliases=["maximum_margin", "最大盈利水平"],
)
class MaximumMarginFactor(FactorBase):
    name = "maximum_margin"
    category = "quality"
    description = "最大盈利水平 = max(margin_stability, DEGM_8y)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        ms_factor = FactorRegistry.get("margin_stability")
        degm_8y_factor = FactorRegistry.get("DEGM_8y")

        if ms_factor is None or degm_8y_factor is None:
            return pd.Series(dtype=float)

        sub_kwargs = {k: v for k, v in kwargs.items() if k != "count"}
        ms = ms_factor.compute(symbol, end_date=end_date, **sub_kwargs)
        degm_8y = degm_8y_factor.compute(symbol, end_date=end_date, **sub_kwargs)

        common_idx = ms.index.intersection(degm_8y.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = pd.DataFrame({"ms": ms.loc[common_idx], "degm_8y": degm_8y.loc[common_idx]}).max(axis=1)
        return _apply_filter(result, end_date, **kwargs)


@FactorRegistry.register(
    "mlev",
    aliases=["mlev"],
)
class MLEVFactor(FactorBase):
    name = "mlev"
    category = "quality"
    description = "市场杠杆 = (总负债 + 市值) / 市值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)
        if balance.empty:
            return pd.Series(dtype=float)

        if "total_liabilities" not in balance.columns:
            return pd.Series(dtype=float)

        total_liab = balance["total_liabilities"].astype(float)

        valuation = self.data_source.get_valuation(symbol, end_date=end_date)
        if valuation.empty or "market_cap" not in valuation.columns:
            return pd.Series(dtype=float)

        market_cap = valuation["market_cap"].astype(float)

        common_idx = total_liab.index.intersection(market_cap.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        total_liab = total_liab.loc[common_idx]
        market_cap = market_cap.loc[common_idx]

        result = (total_liab + market_cap) / market_cap.replace(0, np.nan)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


# (已删除) net_asset_growth_rate 与 financials.py 的版本代码完全相同，统一使用 financials.py 版本
# @FactorRegistry.register(
#     "net_asset_growth_rate",
#     aliases=["net_asset_growth_rate"],
# )
# class NetAssetGrowthRateFactor(FactorBase):
#     name = "net_asset_growth_rate"
#     category = "quality"
#     description = "净资产增长率 = (当季股东权益 / 三季度前股东权益) - 1"
# 
#     def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
#         balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
#         balance = _normalize_balance(balance_raw)
# 
#         if balance.empty or "total_equity" not in balance.columns:
#             return pd.Series(dtype=float)
# 
#         total_equity = balance["total_equity"].astype(float)
#         if len(total_equity) < 4:
#             return pd.Series(dtype=float)
# 
#         equity_prev = total_equity.shift(3)
#         result = safe_divide(total_equity, equity_prev) - 1
#         return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "net_non_operating_income_to_total_profit",
    aliases=["net_non_operating_income_to_total_profit"],
)
class NetNonOperatingIncomeToTotalProfitFactor(FactorBase):
    name = "net_non_operating_income_to_total_profit"
    category = "quality"
    description = "营业外收支利润净额 / 利润总额"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "total_profit" not in income.columns:
            return pd.Series(dtype=float)

        total_profit = income["total_profit"].astype(float)
        noi = income.get("non_operating_income", pd.Series(0.0, index=income.index)).astype(float)
        noe = income.get("non_operating_expense", pd.Series(0.0, index=income.index)).astype(float)

        net_noi = noi - noe
        result = safe_divide(net_noi, total_profit)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "net_operate_cash_flow_to_asset",
    aliases=["net_operate_cash_flow_to_asset", "总资产现金回收率"],
)
class NetOperateCashFlowToAssetFactor(FactorBase):
    name = "net_operate_cash_flow_to_asset"
    category = "quality"
    description = "总资产现金回收率 = 经营活动产生的现金流量净额(ttm) / 总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        cashflow = _normalize_cashflow(cashflow_raw)
        balance = _normalize_balance(balance_raw)

        if cashflow.empty or balance.empty:
            return pd.Series(dtype=float)
        if "net_operate_cash_flow" not in cashflow.columns or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        nocf = cashflow["net_operate_cash_flow"].astype(float)
        total_assets = balance["total_assets"].astype(float)

        common_idx = nocf.index.intersection(total_assets.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        nocf = nocf.loc[common_idx]
        total_assets = total_assets.loc[common_idx]

        ttm_nocf = _calc_ttm(nocf)
        result = safe_divide(ttm_nocf, total_assets)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "net_operate_cash_flow_to_net_debt",
    aliases=["net_operate_cash_flow_to_net_debt"],
)
class NetOperateCashFlowToNetDebtFactor(FactorBase):
    name = "net_operate_cash_flow_to_net_debt"
    category = "quality"
    description = "经营活动产生现金流量净额 / 净债务"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        cashflow = _normalize_cashflow(cashflow_raw)
        balance = _normalize_balance(balance_raw)

        if cashflow.empty or balance.empty:
            return pd.Series(dtype=float)
        if "net_operate_cash_flow" not in cashflow.columns:
            return pd.Series(dtype=float)

        nocf = cashflow["net_operate_cash_flow"].astype(float)
        total_liab = balance.get("total_liabilities", pd.Series(np.nan, index=balance.index)).astype(float)
        monetary = balance.get("monetary_fund", pd.Series(0.0, index=balance.index)).astype(float)

        net_debt = total_liab - monetary

        common_idx = nocf.index.intersection(net_debt.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        nocf = nocf.loc[common_idx]
        net_debt = net_debt.loc[common_idx]

        result = safe_divide(nocf, net_debt)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "net_operate_cash_flow_to_operate_income",
    aliases=["net_operate_cash_flow_to_operate_income"],
)
class NetOperateCashFlowToOperateIncomeFactor(FactorBase):
    name = "net_operate_cash_flow_to_operate_income"
    category = "quality"
    description = "经营活动产生的现金流量净额与经营活动净收益之比"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        cashflow = _normalize_cashflow(cashflow_raw)
        income = _normalize_income(income_raw)

        if cashflow.empty or income.empty:
            return pd.Series(dtype=float)
        if "net_operate_cash_flow" not in cashflow.columns:
            return pd.Series(dtype=float)

        nocf = cashflow["net_operate_cash_flow"].astype(float)
        net_operate_income = income.get("net_operate_income", pd.Series(np.nan, index=income.index)).astype(float)

        common_idx = nocf.index.intersection(net_operate_income.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        nocf = nocf.loc[common_idx]
        net_operate_income = net_operate_income.loc[common_idx]

        result = safe_divide(nocf, net_operate_income)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "net_operate_cash_flow_to_total_current_liability",
    aliases=["net_operate_cash_flow_to_total_current_liability", "现金流动负债比"],
)
class NetOperateCashFlowToTotalCurrentLiabilityFactor(FactorBase):
    name = "net_operate_cash_flow_to_total_current_liability"
    category = "quality"
    description = "现金流动负债比 = 经营活动产生的现金流量净额(TTM) / 流动负债合计"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        cashflow = _normalize_cashflow(cashflow_raw)
        balance = _normalize_balance(balance_raw)

        if cashflow.empty or balance.empty:
            return pd.Series(dtype=float)
        if "net_operate_cash_flow" not in cashflow.columns or "current_liabilities" not in balance.columns:
            return pd.Series(dtype=float)

        nocf = cashflow["net_operate_cash_flow"].astype(float)
        current_liab = balance["current_liabilities"].astype(float)

        common_idx = nocf.index.intersection(current_liab.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        nocf = nocf.loc[common_idx]
        current_liab = current_liab.loc[common_idx]

        ttm_nocf = _calc_ttm(nocf)
        result = safe_divide(ttm_nocf, current_liab)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "net_operate_cash_flow_to_total_liability",
    aliases=["net_operate_cash_flow_to_total_liability"],
)
class NetOperateCashFlowToTotalLiabilityFactor(FactorBase):
    name = "net_operate_cash_flow_to_total_liability"
    category = "quality"
    description = "经营活动产生的现金流量净额 / 负债合计"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        cashflow = _normalize_cashflow(cashflow_raw)
        balance = _normalize_balance(balance_raw)

        if cashflow.empty or balance.empty:
            return pd.Series(dtype=float)
        if "net_operate_cash_flow" not in cashflow.columns or "total_liabilities" not in balance.columns:
            return pd.Series(dtype=float)

        nocf = cashflow["net_operate_cash_flow"].astype(float)
        total_liab = balance["total_liabilities"].astype(float)

        common_idx = nocf.index.intersection(total_liab.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        nocf = nocf.loc[common_idx]
        total_liab = total_liab.loc[common_idx]

        result = safe_divide(nocf, total_liab)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "net_operating_cash_flow_coverage",
    aliases=["net_operating_cash_flow_coverage", "净利润现金含量"],
)
class NetOperatingCashFlowCoverageFactor(FactorBase):
    name = "net_operating_cash_flow_coverage"
    category = "quality"
    description = "净利润现金含量 = 经营活动产生的现金流量净额 / 归属于母公司所有者的净利润"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        cashflow = _normalize_cashflow(cashflow_raw)
        income = _normalize_income(income_raw)

        if cashflow.empty or income.empty:
            return pd.Series(dtype=float)
        if "net_operate_cash_flow" not in cashflow.columns or "net_profit_parent" not in income.columns:
            return pd.Series(dtype=float)

        nocf = cashflow["net_operate_cash_flow"].astype(float)
        net_profit_parent = income["net_profit_parent"].astype(float)

        common_idx = nocf.index.intersection(net_profit_parent.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        nocf = nocf.loc[common_idx]
        net_profit_parent = net_profit_parent.loc[common_idx]

        result = safe_divide(nocf, net_profit_parent)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "net_profit_ratio",
    aliases=["net_profit_ratio", "net_profit_margin"],
)
class NetProfitRatioQualityFactor(FactorBase):
    name = "net_profit_ratio"
    category = "quality"
    description = "销售净利率 = 净利润(TTM) / 营业收入(TTM)"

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
        common_idx = net_profit.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        net_profit = net_profit.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_profit = _calc_ttm(net_profit)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_profit, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "non_current_asset_ratio",
    aliases=["non_current_asset_ratio", "非流动资产比率"],
)
class NonCurrentAssetRatioFactor(FactorBase):
    name = "non_current_asset_ratio"
    category = "quality"
    description = "非流动资产比率 = 非流动资产合计 / 总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        balance = _normalize_balance(balance_raw)

        if balance.empty or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        total_assets = balance["total_assets"].astype(float)
        nca = balance.get("non_current_assets", pd.Series(np.nan, index=balance.index)).astype(float)

        result = safe_divide(nca, total_assets)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "operating_cost_to_operating_revenue_ratio",
    aliases=["operating_cost_to_operating_revenue_ratio", "销售成本率"],
)
class OperatingCostToOperatingRevenueRatioFactor(FactorBase):
    name = "operating_cost_to_operating_revenue_ratio"
    category = "quality"
    description = "销售成本率 = 营业成本(TTM) / 营业收入(TTM)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "operating_cost" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        common_idx = cost.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_cost = _calc_ttm(cost)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_cost, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "operating_profit_growth_rate",
    aliases=["operating_profit_growth_rate", "operating_profit_growth", "营业利润增长率"],
)
class OperatingProfitGrowthRateFactor(FactorBase):
    name = "operating_profit_growth_rate"
    category = "quality"
    description = "营业利润增长率 = (今年营业利润(TTM) / 去年营业利润(TTM)) - 1"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "operating_profit" not in income.columns:
            return pd.Series(dtype=float)

        op = income["operating_profit"].astype(float)
        if len(op) < 8:
            return pd.Series(dtype=float)

        ttm_op = _calc_ttm(op)
        ttm_op_last_year = ttm_op.shift(4)
        result = safe_divide(ttm_op, ttm_op_last_year) - 1
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "operating_profit_ratio",
    aliases=["operating_profit_ratio", "营业利润率"],
)
class OperatingProfitRatioFactor(FactorBase):
    name = "operating_profit_ratio"
    category = "quality"
    description = "营业利润率 = 营业利润(TTM) / 营业收入(TTM)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "operating_profit" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        op = income["operating_profit"].astype(float)
        common_idx = op.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        op = op.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_op = _calc_ttm(op)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_op, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "operating_profit_to_operating_revenue",
    aliases=["operating_profit_to_operating_revenue", "营业利润与营业总收入之比"],
)
class OperatingProfitToOperatingRevenueFactor(FactorBase):
    name = "operating_profit_to_operating_revenue"
    category = "quality"
    description = "营业利润与营业总收入之比 = 营业利润(TTM) / 营业总收入(TTM)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "operating_profit" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        op = income["operating_profit"].astype(float)
        common_idx = op.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        op = op.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_op = _calc_ttm(op)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_op, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "operating_profit_to_total_profit",
    aliases=["operating_profit_to_total_profit"],
)
class OperatingProfitToTotalProfitFactor(FactorBase):
    name = "operating_profit_to_total_profit"
    category = "quality"
    description = "经营活动净收益 / 利润总额"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "total_profit" not in income.columns:
            return pd.Series(dtype=float)

        total_profit = income["total_profit"].astype(float)
        net_operate_income = income.get("net_operate_income", pd.Series(np.nan, index=income.index)).astype(float)

        result = safe_divide(net_operate_income, total_profit)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "operating_tax_to_operating_revenue_ratio_ttm",
    aliases=["operating_tax_to_operating_revenue_ratio_ttm", "销售税金率"],
)
class OperatingTaxToOperatingRevenueRatioTTMFactor(FactorBase):
    name = "operating_tax_to_operating_revenue_ratio_ttm"
    category = "quality"
    description = "销售税金率 = 营业税金及附加(TTM) / 营业收入(TTM)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "operating_tax" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        op_tax = income["operating_tax"].astype(float)
        common_idx = op_tax.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        op_tax = op_tax.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_tax = _calc_ttm(op_tax)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_tax, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "profit_margin_ttm",
    aliases=["profit_margin_ttm", "销售利润率TTM"],
)
class ProfitMarginTTMFactor(FactorBase):
    name = "profit_margin_ttm"
    category = "quality"
    description = "销售利润率TTM = 营业利润 / 营业收入"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "operating_profit" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        op = income["operating_profit"].astype(float)
        common_idx = op.index.intersection(revenue.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        op = op.loc[common_idx]
        revenue = revenue.loc[common_idx]

        result = safe_divide(op, revenue)
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# 回报率类 (23-27)
# ============================================================================

@FactorRegistry.register(
    "quick_ratio",
    aliases=["quick_ratio", "速动比率"],
)
class QuickRatioFactor(FactorBase):
    name = "quick_ratio"
    category = "quality"
    description = "速动比率 = (流动资产 - 存货) / 流动负债"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        required = ["current_assets", "current_liabilities", "inventory"]
        if not all(c in df.columns for c in required):
            return pd.Series(dtype=float)

        current_assets = df["current_assets"].astype(float)
        current_liabilities = df["current_liabilities"].astype(float)
        inventory = df["inventory"].astype(float)

        quick_assets = current_assets - inventory
        ratio = safe_divide(quick_assets, current_liabilities)

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio

# (已删除) rnoa_ttm 与 financials.py 的 rnoa_ttm 同名但公式不同。financials.py 使用直接法（NOA = total_assets - current_liab）更可靠，保留该版本
# @FactorRegistry.register(
#     "rnoa_ttm",
#     aliases=["rnoa_ttm"],
# )
# class RNOATTMQualityFactor(FactorBase):
#     name = "rnoa_ttm"
#     category = "quality"
#     description = "经营资产回报率TTM = 销售利润率 * 经营资产周转率"
# 
#     def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
#         income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
#         balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
#         income = _normalize_income(income_raw)
#         balance = _normalize_balance(balance_raw)
# 
#         if income.empty or balance.empty:
#             return pd.Series(dtype=float)
# 
#         revenue = _get_revenue(income)
#         if revenue is None:
#             return pd.Series(dtype=float)
# 
#         if "operating_profit" in income.columns:
#             op_profit = income["operating_profit"].astype(float)
#         elif "total_profit" in income.columns:
#             op_profit = income["total_profit"].astype(float)
#         else:
#             return pd.Series(dtype=float)
# 
#         total_assets = balance.get("total_assets", pd.Series(np.nan, index=balance.index)).astype(float)
# 
#         common_idx = revenue.index.intersection(op_profit.index).intersection(total_assets.index)
#         if len(common_idx) < 4:
#             return pd.Series(dtype=float)
# 
#         revenue = revenue.loc[common_idx]
#         op_profit = op_profit.loc[common_idx]
#         total_assets = total_assets.loc[common_idx]
# 
#         ttm_revenue = _calc_ttm(revenue)
#         ttm_op_profit = _calc_ttm(op_profit)
# 
#         profit_margin = safe_divide(ttm_op_profit, ttm_revenue)
#         asset_turnover = safe_divide(ttm_revenue, total_assets)
# 
#         result = profit_margin * asset_turnover
#         return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "roa_ttm_eop",
    aliases=["roa_ttm_eop", "资产回报率TTM(期末)"],
)
class ROATTMQualityFactor(FactorBase):
    name = "roa_ttm_eop"
    category = "quality"
    description = "资产回报率TTM(EOP) = 净利润(TTM) / 期末总资产 (区别于 financials.py roa_ttm 使用平均资产)"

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

        ttm_profit = _calc_ttm(net_profit)
        result = safe_divide(ttm_profit, total_assets)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "roa_ttm_8y",
    aliases=["roa_ttm_8y", "长期资产回报率TTM"],
)
class ROATTM8YFactor(FactorBase):
    name = "roa_ttm_8y"
    category = "quality"
    description = "长期资产回报率TTM = 8年(1+roa_ttm)的乘积 ^ (1/8) - 1，至少要有近4年数据"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        roa_factor = FactorRegistry.get("roa_ttm")
        if roa_factor is None:
            return pd.Series(dtype=float)

        count = kwargs.get("count")
        internal_count = (count + 32) if count else 70

        kwargs_internal = kwargs.copy()
        kwargs_internal["count"] = internal_count
        kwargs_internal.pop("end_date", None)

        roa = roa_factor.compute(symbol, **kwargs_internal)
        if len(roa) < 16:
            return pd.Series(dtype=float)

        one_plus_roa = 1 + roa
        cumulative_product = one_plus_roa.rolling(window=32, min_periods=16).apply(lambda x: np.nanprod(x), raw=True)
        result = cumulative_product ** (1.0 / 8) - 1
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "roe_ttm",
    aliases=["roe_ttm", "权益回报率TTM"],
)
class ROETTMQualityFactor(FactorBase):
    name = "roe_ttm"
    category = "quality"
    description = "权益回报率TTM = 净利润(TTM) / 平均股东权益"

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
        total_equity = balance["total_equity"].astype(float)

        common_idx = net_profit.index.intersection(total_equity.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        net_profit = net_profit.loc[common_idx]
        total_equity = total_equity.loc[common_idx]

        avg_equity = (total_equity + total_equity.shift(1)) / 2
        ttm_profit = _calc_ttm(net_profit)
        result = safe_divide(ttm_profit, avg_equity)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "roe_ttm_8y",
    aliases=["roe_ttm_8y", "长期权益回报率TTM"],
)
class ROETTM8YFactor(FactorBase):
    name = "roe_ttm_8y"
    category = "quality"
    description = "长期权益回报率TTM = 8年(1+roe_ttm)的累乘 ^ (1/8) - 1，至少要有近4年数据"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        roe_factor = FactorRegistry.get("roe_ttm")
        if roe_factor is None:
            return pd.Series(dtype=float)

        count = kwargs.get("count")
        internal_count = (count + 32) if count else 70

        kwargs_internal = kwargs.copy()
        kwargs_internal["count"] = internal_count
        kwargs_internal.pop("end_date", None)

        roe = roe_factor.compute(symbol, **kwargs_internal)
        if len(roe) < 16:
            return pd.Series(dtype=float)

        one_plus_roe = 1 + roe
        cumulative_product = one_plus_roe.rolling(window=32, min_periods=16).apply(lambda x: np.nanprod(x), raw=True)
        result = cumulative_product ** (1.0 / 8) - 1
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "quality_roic_ttm",
    aliases=["quality_roic_ttm", "投资资本回报率TTM"],
)
class ROICTTMQualityFactor(FactorBase):
    name = "quality_roic_ttm"
    category = "quality"
    description = "投资资本回报率TTM = 归母股东净利润(TTM) / 前4季度投资资本均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)
        if "net_profit_parent" not in income.columns:
            return pd.Series(dtype=float)

        net_profit_parent = income["net_profit_parent"].astype(float)

        equity = balance.get("total_equity", pd.Series(np.nan, index=balance.index)).astype(float)
        total_liab = balance.get("total_liabilities", pd.Series(np.nan, index=balance.index)).astype(float)

        ap = balance.get("accounts_payable", pd.Series(0.0, index=balance.index)).astype(float)
        adv = balance.get("advance_receipts", pd.Series(0.0, index=balance.index)).astype(float)
        emp_pay = balance.get("employee_payables", pd.Series(0.0, index=balance.index)).astype(float)
        tax_pay = balance.get("tax_payables", pd.Series(0.0, index=balance.index)).astype(float)
        other_pay = balance.get("other_payables", pd.Series(0.0, index=balance.index)).astype(float)
        def_inc = balance.get("deferred_income", pd.Series(0.0, index=balance.index)).astype(float)
        other_cl = balance.get("other_current_liabilities", pd.Series(0.0, index=balance.index)).astype(float)

        non_current_liab = balance.get("non_current_liabilities", pd.Series(np.nan, index=balance.index)).astype(float)
        long_term_debt = balance.get("long_term_debt", pd.Series(0.0, index=balance.index)).astype(float)
        bonds_payable = balance.get("bonds_payable", pd.Series(0.0, index=balance.index)).astype(float)

        interest_free_current = ap + adv + emp_pay + tax_pay + other_pay + def_inc + other_cl
        interest_free_non_current = non_current_liab - long_term_debt - bonds_payable

        invested_capital = equity + total_liab - interest_free_current - interest_free_non_current

        common_idx = net_profit_parent.index.intersection(invested_capital.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        net_profit_parent = net_profit_parent.loc[common_idx]
        invested_capital = invested_capital.loc[common_idx]

        ttm_profit = _calc_ttm(net_profit_parent)
        avg_ic = _calc_avg_q(invested_capital)
        result = safe_divide(ttm_profit, avg_ic)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "sale_expense_to_operating_revenue",
    aliases=["sale_expense_to_operating_revenue", "营业费用与营业总收入之比"],
)
class SaleExpenseToOperatingRevenueFactor(FactorBase):
    name = "sale_expense_to_operating_revenue"
    category = "quality"
    description = "营业费用与营业总收入之比 = 销售费用(TTM) / 营业总收入(TTM)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "sale_expense" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        sale_exp = income["sale_expense"].astype(float)
        common_idx = sale_exp.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        sale_exp = sale_exp.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_sale = _calc_ttm(sale_exp)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_sale, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

# (已删除) super_quick_ratio 与 quick_ratio 完全重复（公式相同），统一使用 quick_ratio
# @FactorRegistry.register(
#     "super_quick_ratio",
#     aliases=["super_quick_ratio", "超速动比率"],
# )
# class SuperQuickRatioFactor(FactorBase):
#     name = "super_quick_ratio"
#     category = "quality"
#     description = "超速动比率 = (流动资产 - 存货) / 流动负债"
# 
#     def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
#         df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
#         if df.empty:
#             return pd.Series(dtype=float)
# 
#         required = ["current_assets", "current_liabilities"]
#         if not all(c in df.columns for c in required):
#             return pd.Series(dtype=float)
# 
#         current_assets = df["current_assets"].astype(float)
#         current_liabilities = df["current_liabilities"].astype(float)
# 
#         if "inventory" not in df.columns:
#             return pd.Series(dtype=float)
# 
#         inventory = df["inventory"].astype(float)
# 
#         quick_assets = current_assets - inventory
#         ratio = safe_divide(quick_assets, current_liabilities)
# 
#         if end_date:
#             ratio = ratio[ratio.index <= pd.Timestamp(end_date)]
# 
#         count = kwargs.get("count")
#         if count is not None and count > 0:
#             ratio = ratio.tail(count)
# 
#         return ratio

@FactorRegistry.register(
    "total_asset_turnover_rate",
    aliases=["asset_turnover"],
)
class TotalAssetTurnoverRateFactor(FactorBase):
    name = "total_asset_turnover_rate"
    category = "quality"
    description = "总资产周转率 = 营业收入(ttm) / 总资产"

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

        total_assets = balance["total_assets"].astype(float)
        common_idx = revenue.index.intersection(total_assets.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        total_assets = total_assets.loc[common_idx]

        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_revenue, total_assets)
        return _apply_filter(result, end_date, **kwargs)

@FactorRegistry.register(
    "total_profit_to_cost_ratio",
    aliases=["total_profit_to_cost_ratio", "成本费用利润率"],
)
class TotalProfitToCostRatioFactor(FactorBase):
    name = "total_profit_to_cost_ratio"
    category = "quality"
    description = "成本费用利润率 = 利润总额 / (营业成本+财务费用+销售费用+管理费用)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "total_profit" not in income.columns:
            return pd.Series(dtype=float)

        total_profit = income["total_profit"].astype(float)
        op_cost = income.get("operating_cost", pd.Series(0.0, index=income.index)).astype(float)
        fin_exp = income.get("financial_expense", pd.Series(0.0, index=income.index)).astype(float)
        sale_exp = income.get("sale_expense", pd.Series(0.0, index=income.index)).astype(float)
        admin_exp = income.get("admin_expense", pd.Series(0.0, index=income.index)).astype(float)

        total_cost = op_cost + fin_exp + sale_exp + admin_exp
        result = safe_divide(total_profit, total_cost)
        return _apply_filter(result, end_date, **kwargs)


__all__ = [
    # 周转率类
    "QualityAccountsPayableTurnoverDaysFactor",
    "AccountReceivableTurnoverDaysFactor",
    "InventoryTurnoverDaysFactor",
    "InventoryTurnoverRateFactor",
    "AccountReceivableTurnoverRateFactor",
    "AccountsPayableTurnoverRateFactor",
    "OperatingCycleFactor",
    "TotalAssetTurnoverRateFactor",
    "CurrentAssetTurnoverRateFactor",
    "FixedAssetsTurnoverRateFactor",
    "EquityTurnoverRateFactor",
    # 利润率类
    "NetProfitRatioQualityFactor",
    "GrossIncomeRatioTTMQualityFactor",
    "OperatingProfitRatioFactor",
    "OperatingProfitToOperatingRevenueFactor",
    "SaleExpenseToOperatingRevenueFactor",
    "AdminExpenseRateFactor",
    "FinancialExpenseRateFactor",
    "OperatingTaxToOperatingRevenueRatioTTMFactor",
    "OperatingCostToOperatingRevenueRatioFactor",
    "DEGMFactor",
    "ProfitMarginTTMFactor",
    # 回报率类
    "ROATTMQualityFactor",
    "ROETTMQualityFactor",
    "ROICTTMQualityFactor",
    "RNOATTMQualityFactor",
    "ROAEBITTTMFactor",
    # 现金流类
    "CFOToEVFactor",
    "NetOperateCashFlowToOperateIncomeFactor",
    "NetOperatingCashFlowCoverageFactor",
    "NetOperateCashFlowToNetDebtFactor",
    "NetOperateCashFlowToAssetFactor",
    "NetOperateCashFlowToTotalLiabilityFactor",
    "NetOperateCashFlowToTotalCurrentLiabilityFactor",
    "CashRateOfSalesFactor",
    "ACCAFactor",
    # 资产结构类
    "FixedAssetRatioFactor",
    "IntangibleAssetRatioFactor",
    "NonCurrentAssetRatioFactor",
    "DebtToAssetRatioQualityFactor",
    "EquityToFixedAssetRatioFactor",
    "LongDebtToAssetRatioFactor",
    "LongTermDebtToAssetRatioQualityFactor",
    "LongDebtToWorkingCapitalRatioFactor",
    # 杠杆类
    "MLEVFactor",
    "DebtToEquityRatioFactor",
    "DebtToTangibleEquityRatioFactor",
    "EquityToAssetRatioFactor",
    "LeverageQualityFactor",
    "SuperQuickRatioFactor",
    "CurrentRatioFactor",
    "LiquidityFactor",
    "LongTermDebtRatioFactor",
    "FinancialLiabilityFactor",
    "QuickRatioFactor",
    # 其他质量指标
    "NetNonOperatingIncomeToTotalProfitFactor",
    "OperatingProfitToTotalProfitFactor",
    "AdjustedProfitToTotalProfitFactor",
    "TotalProfitToCostRatioFactor",
    "GoodsServiceCashToOperatingRevenueTTMFactor",
    "CashToCurrentLiabilityFactor",
    "InvestIncomeAssociatesToTotalProfitFactor",
    "OperatingProfitGrowthRateFactor",
    "NetAssetGrowthRateFactor",
    "LVGIFactor",
    "SGIFactor",
    "GMIFactor",
    "DSRIFactor",
    "SGAIFactor",
    "ROETTM8YFactor",
    "ROATTM8YFactor",
    "DEGM8YFactor",
    "MarginStabilityFactor",
    "MaximumMarginFactor",
]
