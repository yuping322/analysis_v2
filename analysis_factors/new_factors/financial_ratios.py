"""
财报比率因子 — 匹配商业数据源的财务类因子

这些因子可通过现有财务报表数据计算。
"""
from __future__ import annotations

import pandas as pd

from analysis_v2.core.utils import calc_ttm, safe_divide
from analysis_v2.factors.base import FactorBase, FactorRegistry

# ============================================================================
# 内部辅助函数
# ============================================================================

def _normalize_income(df: pd.DataFrame) -> pd.DataFrame:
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
        if old in df.columns:
            mapped = pd.to_numeric(df[old], errors="coerce")
            if new in df.columns:
                df[new] = df[new].fillna(mapped)
            else:
                df[new] = mapped
    return df.sort_index()


def _normalize_balance(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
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
        if old in df.columns:
            mapped = pd.to_numeric(df[old], errors="coerce")
            if new in df.columns:
                df[new] = df[new].fillna(mapped)
            else:
                df[new] = mapped
    return df.sort_index()


def _normalize_cashflow(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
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
        if old in df.columns:
            mapped = pd.to_numeric(df[old], errors="coerce")
            if new in df.columns:
                df[new] = df[new].fillna(mapped)
            else:
                df[new] = mapped
    return df.sort_index()


def _get_financial_data(symbol: str, end_date: str, data_source) -> tuple:
    income = data_source.get_financial(symbol, table="income", period="quarterly")
    income = _normalize_income(income) if income is not None and not income.empty else pd.DataFrame()

    balance = data_source.get_financial(symbol, table="balance", period="quarterly")
    balance = _normalize_balance(balance) if balance is not None and not balance.empty else pd.DataFrame()

    cashflow = data_source.get_financial(symbol, table="cashflow", period="quarterly")
    cashflow = _normalize_cashflow(cashflow) if cashflow is not None and not cashflow.empty else pd.DataFrame()

    return income, balance, cashflow


def _get_col(df: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    if df is None or df.empty:
        return None
    for col in candidates:
        if col in df.columns:
            return df[col].astype(float)
    return None


def _get_revenue(income: pd.DataFrame) -> pd.Series | None:
    return _get_col(income, ["operating_revenue", "total_revenue", "营业收入", "营业总收入"])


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


def _apply_filter(result: pd.Series, end_date: str | None = None, **kwargs) -> pd.Series:
    if result.empty:
        return result
    if end_date:
        result = result[result.index <= pd.Timestamp(end_date)]
    count = kwargs.get("count")
    if count is not None and count > 0:
        result = result.tail(count)
    return result


# ============================================================================
# Factor 1: 营业利润/营业总收入
# ============================================================================

@FactorRegistry.register(
    "operating_profit_to_operating_revenue",
    aliases=["营业利润/营业总收入"],
)
class OperatingProfitToOperatingRevenueFactor(FactorBase):
    name = "operating_profit_to_operating_revenue"
    category = "financial"
    description = "营业利润/营业总收入 = 营业利润 / 营业总收入"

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
# Factor 2: 营业利润/利润总额
# ============================================================================

@FactorRegistry.register(
    "operating_profit_to_total_profit",
    aliases=["营业利润/利润总额"],
)
class OperatingProfitToTotalProfitFactor(FactorBase):
    name = "operating_profit_to_total_profit"
    category = "financial"
    description = "营业利润/利润总额 = 营业利润 / 利润总额"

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
# Factor 3: 营业总收入/总股本
# ============================================================================

@FactorRegistry.register(
    "total_operating_revenue_per_share",
    aliases=["营业总收入/总股本"],
)
class TotalOperatingRevenuePerShareFactor(FactorBase):
    name = "total_operating_revenue_per_share"
    category = "financial"
    description = "营业总收入/总股本 = 营业总收入 / 总股本"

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
# Factor 4: 营业总收入TTM/总股本
# ============================================================================

@FactorRegistry.register(
    "total_operating_revenue_per_share_ttm",
    aliases=["营业总收入TTM/总股本"],
)
class TotalOperatingRevenuePerShareTTMFactor(FactorBase):
    name = "total_operating_revenue_per_share_ttm"
    category = "financial"
    description = "营业总收入TTM/总股本 = 营业总收入TTM / 总股本"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income, balance, _ = _get_financial_data(symbol, end_date, self.data_source)
        if income.empty:
            return pd.Series(dtype=float)

        rev = _get_revenue(income)
        shares = _get_total_shares(income, balance)
        if rev is None or shares is None:
            return pd.Series(dtype=float)

        rev_ttm = calc_ttm(rev)
        common_idx = rev_ttm.index.intersection(shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(rev_ttm.loc[common_idx], shares.loc[common_idx])
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 5: 营业总成本TTM
# ============================================================================

@FactorRegistry.register(
    "total_operating_cost_ttm",
    aliases=["营业总成本TTM"],
)
class TotalOperatingCostTTMFactor(FactorBase):
    name = "total_operating_cost_ttm"
    category = "financial"
    description = "营业总成本TTM = 最近4个季度营业成本之和"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income, _, _ = _get_financial_data(symbol, end_date, self.data_source)
        if income.empty:
            return pd.Series(dtype=float)

        cost = _get_col(income, ["operating_cost", "营业成本"])
        if cost is None:
            return pd.Series(dtype=float)

        result = calc_ttm(cost)
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 6: 营业成本/营业总收入
# ============================================================================

@FactorRegistry.register(
    "operating_cost_to_operating_revenue_ratio",
    aliases=["营业成本/营业总收入"],
)
class OperatingCostToOperatingRevenueRatioFactor(FactorBase):
    name = "operating_cost_to_operating_revenue_ratio"
    category = "financial"
    description = "营业成本/营业总收入 = 营业成本 / 营业总收入"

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
# Factor 7: 净利润TTM/营业总收入TTM
# ============================================================================

@FactorRegistry.register(
    "net_profit_to_total_operate_revenue_ttm",
    aliases=["净利润TTM/营业总收入TTM"],
)
class NetProfitToTotalOperateRevenueTTMFactor(FactorBase):
    name = "net_profit_to_total_operate_revenue_ttm"
    category = "financial"
    description = "净利润TTM/营业总收入TTM = 净利润TTM / 营业总收入TTM"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income, _, _ = _get_financial_data(symbol, end_date, self.data_source)
        if income.empty:
            return pd.Series(dtype=float)

        np_col = _get_col(income, ["net_profit", "净利润"])
        rev = _get_revenue(income)
        if np_col is None or rev is None:
            return pd.Series(dtype=float)

        np_ttm = calc_ttm(np_col)
        rev_ttm = calc_ttm(rev)
        common_idx = np_ttm.index.intersection(rev_ttm.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(np_ttm.loc[common_idx], rev_ttm.loc[common_idx])
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 8: 利润总额/营业总成本
# ============================================================================

@FactorRegistry.register(
    "total_profit_to_cost_ratio",
    aliases=["利润总额/营业总成本"],
)
class TotalProfitToCostRatioFactor(FactorBase):
    name = "total_profit_to_cost_ratio"
    category = "financial"
    description = "利润总额/营业总成本 = 利润总额 / 营业成本"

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
# Factor 9: 营业收入TTM/总市值
# ============================================================================

@FactorRegistry.register(
    "sales_to_price_ratio",
    aliases=["营业收入TTM/总市值"],
)
class SalesToPriceRatioFactor(FactorBase):
    name = "sales_to_price_ratio"
    category = "financial"
    description = "营业收入TTM/总市值 = 营业收入TTM / 总市值"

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

        rev_ttm = calc_ttm(rev)
        common_idx = rev_ttm.index.intersection(market_cap.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(rev_ttm.loc[common_idx], market_cap.loc[common_idx])
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 10: 总资产增长率 (同比)
# ============================================================================

@FactorRegistry.register(
    "total_asset_growth_rate",
    aliases=["总资产增长率"],
)
class TotalAssetGrowthRateFactor(FactorBase):
    name = "total_asset_growth_rate"
    category = "financial"
    description = "总资产增长率(同比) = (本期总资产 - 去年同期总资产) / |去年同期总资产|"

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
# Factor 11: 营业利润增长率 (同比)
# ============================================================================

@FactorRegistry.register(
    "operating_profit_growth_rate",
    aliases=["营业利润增长率"],
)
class OperatingProfitGrowthRateFactor(FactorBase):
    name = "operating_profit_growth_rate"
    category = "financial"
    description = "营业利润增长率(同比) = (本期营业利润 - 去年同期营业利润) / |去年同期营业利润|"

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
# Factor 12: 营收增长率 (同比)
# ============================================================================

@FactorRegistry.register(
    "sales_growth",
    aliases=["营收增长率"],
)
class SalesGrowthFactor(FactorBase):
    name = "sales_growth"
    category = "financial"
    description = "营收增长率(同比) = (本期营业收入 - 去年同期营业收入) / |去年同期营业收入|"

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
# Factor 13: 非流动资产/总资产
# ============================================================================

@FactorRegistry.register(
    "non_current_asset_ratio",
    aliases=["非流动资产/总资产"],
)
class NonCurrentAssetRatioFactor(FactorBase):
    name = "non_current_asset_ratio"
    category = "financial"
    description = "非流动资产/总资产 = 非流动资产 / 总资产"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        _, balance, _ = _get_financial_data(symbol, end_date, self.data_source)
        if balance.empty:
            return pd.Series(dtype=float)

        nca = _get_col(balance, ["non_current_assets", "非流动资产合计"])
        ta = _get_col(balance, ["total_assets", "资产总计"])
        if nca is None or ta is None:
            return pd.Series(dtype=float)

        common_idx = nca.index.intersection(ta.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(nca.loc[common_idx], ta.loc[common_idx])
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# Factor 14: 销售费用/营业总收入
# ============================================================================

@FactorRegistry.register(
    "sale_expense_to_operating_revenue",
    aliases=["销售费用/营业总收入"],
)
class SaleExpenseToOperatingRevenueFactor(FactorBase):
    name = "sale_expense_to_operating_revenue"
    category = "financial"
    description = "销售费用/营业总收入 = 销售费用 / 营业总收入"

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
# Factor 15: 季均换手率 (60日均值)
# ============================================================================

@FactorRegistry.register(
    "average_share_turnover_quarterly",
    aliases=["季均换手率"],
)
class AverageShareTurnoverQuarterlyFactor(FactorBase):
    name = "average_share_turnover_quarterly"
    category = "financial"
    description = "季均换手率 = 60日换手率均值"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 60, 300) if count else 300
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        if "turnover_rate" not in df.columns:
            return pd.Series(dtype=float)

        result = df["turnover_rate"].astype(float).rolling(window=60, min_periods=60).mean()
        return _apply_filter(result, end_date, **kwargs)
