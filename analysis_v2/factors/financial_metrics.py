"""
财务指标因子模块

实现聚宽 indicator.* 系列财务指标因子：
- eps                          每股收益
- net_assets_per_share         每股净资产
- roe_pct                      净资产收益率%
- roa_pct                      总资产收益率%
- net_profit_margin_pct        净利润率%
- gross_profit_margin_pct      销售毛利率%
- inc_net_profit_yoy           净利润同比增长%
- inc_revenue_yoy              营业收入同比增长%
- inc_total_revenue_yoy        营业总收入同比增长%
- inc_op_profit_yoy            营业利润同比增长%
- inc_return                   ROE变化
- ocf_to_op_profit             经营现金流/营业利润
- ocf_to_revenue               经营现金流/营业收入
- adjusted_profit              扣非净利润

数据通过 AbstractDataSource 抽象接口获取：
- get_financial(table="income")    → 利润表
- get_financial(table="balance")   → 资产负债表
- get_financial(table="cashflow")  → 现金流量表
- get_finance_indicators()         → 预计算财务指标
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


def _calc_yoy_growth(series: pd.Series) -> pd.Series:
    """Calculate YoY growth with quarter-aware alignment."""
    if series.empty or len(series) < 2:
        return pd.Series(dtype=float)

    df = series.to_frame(name="value")
    df["year"] = df.index.year
    df["quarter"] = df.index.quarter

    result = pd.Series(dtype=float, index=series.index)

    for idx in df.index:
        current_year = df.loc[idx, "year"]
        current_quarter = df.loc[idx, "quarter"]

        same_quarter_prev_year = df[
            (df["year"] == current_year - 1) & (df["quarter"] == current_quarter)
        ]

        if len(same_quarter_prev_year) == 0:
            result.loc[idx] = np.nan
            continue

        prev_value = same_quarter_prev_year["value"].iloc[-1]
        curr_value = df.loc[idx, "value"]
        result.loc[idx] = safe_divide(curr_value - prev_value, np.abs(prev_value))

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

        net_profit = _get_col(income, ["net_profit", "净利润"])
        total_shares = _get_col(income, ["total_shares", "总股本", "期末总股本"])

        if net_profit is None or total_shares is None:
            return pd.Series(dtype=float)

        series = safe_divide(net_profit, total_shares)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("net_assets_per_share", aliases=["net_assets", "net_asset_per_share", "每股净资产", "BPS"])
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


@FactorRegistry.register("roe_pct", aliases=["roe_percentage", "ROE%", "净资产收益率%"])
class ROEPctFactor(FactorBase):
    name = "roe_pct"
    category = "financial"
    description = "净资产收益率%（净利润 / 净资产 * 100）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "roe" in indicators.columns:
            series = indicators["roe"].astype(float) * 100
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


@FactorRegistry.register("roa_pct", aliases=["roa_percentage", "ROA%", "总资产收益率%"])
class ROAPctFactor(FactorBase):
    name = "roa_pct"
    category = "financial"
    description = "总资产收益率%（净利润 / 总资产 * 100）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "roa" in indicators.columns:
            series = indicators["roa"].astype(float) * 100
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


@FactorRegistry.register("net_profit_margin_pct", aliases=["net_profit_margin_pct", "净利率%"])
class NetProfitMarginPctFactor(FactorBase):
    name = "net_profit_margin_pct"
    category = "financial"
    description = "净利润率%（净利润 / 营业收入 * 100）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "net_profit_margin" in indicators.columns:
            series = indicators["net_profit_margin"].astype(float) * 100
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


@FactorRegistry.register("gross_profit_margin_pct", aliases=["gross_profit_margin_pct", "毛利率%"])
class GrossProfitMarginPctFactor(FactorBase):
    name = "gross_profit_margin_pct"
    category = "financial"
    description = "销售毛利率%（(营业收入 - 营业成本) / 营业收入 * 100）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "gross_profit_margin" in indicators.columns:
            series = indicators["gross_profit_margin"].astype(float) * 100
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

        roe = roe_factor.compute(symbol, end_date=None, **kwargs)
        if roe.empty:
            return pd.Series(dtype=float)

        series = roe - roe.shift(4)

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
        except Exception:
            pass

        if ocf is None:
            # No cash flow data available; return NaN rather than using inaccurate proxy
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
        except Exception:
            pass

        if ocf is None:
            # No cash flow data available; return NaN rather than using inaccurate proxy
            ocf = pd.Series(np.nan, index=revenue.index)

        series = safe_divide(ocf, revenue)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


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
            "扣除非经常性损益后的净利润",
            "deducted_net_profit",
            "扣非净利润",
            "净利润(扣除非经常性损益)",
        ])

        if adjusted is None:
            net_profit = _get_col(income, ["net_profit", "净利润"])
            if net_profit is None:
                return pd.Series(dtype=float)
            # No deducted non-recurring profit data; use net_profit as fallback
            adjusted = net_profit

        if end_date:
            adjusted = adjusted[adjusted.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            adjusted = adjusted.tail(count)

        return adjusted


@FactorRegistry.register("ebit", aliases=["EBIT", "息税前利润"])
class EBITFactor(FactorBase):
    name = "ebit"
    category = "financial"
    description = "息税前利润 = 利润总额 + 财务费用"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        total_profit = _get_col(income, ["total_profit", "利润总额"])
        if total_profit is None:
            return pd.Series(dtype=float)

        financial_expense = _get_col(income, ["financial_expense", "财务费用"])
        if financial_expense is None:
            financial_expense = pd.Series(0.0, index=total_profit.index)

        result = total_profit + financial_expense

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register("ebitda", aliases=["EBITDA", "息税折旧摊销前利润"])
class EBITDAFactor(FactorBase):
    name = "ebitda"
    category = "financial"
    description = "息税折旧摊销前利润 = EBIT + 折旧 + 摊销"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        cashflow = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")

        if income.empty:
            return pd.Series(dtype=float)

        total_profit = _get_col(income, ["total_profit", "利润总额"])
        if total_profit is None:
            return pd.Series(dtype=float)

        financial_expense = _get_col(income, ["financial_expense", "财务费用"])
        if financial_expense is None:
            financial_expense = pd.Series(0.0, index=total_profit.index)

        ebit = total_profit + financial_expense

        depreciation = None
        amortization = None
        if not cashflow.empty:
            depreciation = _get_col(cashflow, [
                "固定资产折旧", "固定资产折旧、油气资产折耗、生产性生物资产折旧",
                "depreciation",
            ])
            amortization = _get_col(cashflow, [
                "无形资产摊销", "无形资产及其他资产摊销",
                "amortization",
            ])

        if depreciation is None:
            depreciation = pd.Series(0.0, index=total_profit.index)
        if amortization is None:
            amortization = pd.Series(0.0, index=total_profit.index)

        common_idx = ebit.index.intersection(depreciation.index).intersection(amortization.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = ebit.loc[common_idx] + depreciation.loc[common_idx] + amortization.loc[common_idx]

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register("net_profit_ttm", aliases=["net_profit_ttm", "净利润TTM"])
class NetProfitTTMFactor(FactorBase):
    name = "net_profit_ttm"
    category = "financial"
    description = "净利润TTM（滚动12个月净利润）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        if net_profit is None:
            return pd.Series(dtype=float)

        result = net_profit.rolling(window=4, min_periods=4).sum()

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register("operating_profit_ttm", aliases=["operating_profit_ttm", "营业利润TTM"])
class OperatingProfitTTMFactor(FactorBase):
    name = "operating_profit_ttm"
    category = "financial"
    description = "营业利润TTM（滚动12个月营业利润）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            return pd.Series(dtype=float)

        result = op_profit.rolling(window=4, min_periods=4).sum()

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register("eps_ttm", aliases=["eps_ttm", "每股收益TTM"])
class EPSTTMFactor(FactorBase):
    name = "eps_ttm"
    category = "financial"
    description = "每股收益TTM（滚动12个月每股收益）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "eps_ttm" in indicators.columns:
            series = indicators["eps_ttm"].astype(float)
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        eps_col = _get_col(income, ["eps", "每股收益", "基本每股收益"])
        if eps_col is None:
            net_profit = _get_col(income, ["net_profit", "净利润"])
            total_shares = _get_col(income, ["total_shares", "总股本", "期末总股本"])
            if net_profit is None or total_shares is None:
                return pd.Series(dtype=float)
            eps_col = safe_divide(net_profit, total_shares)

        result = eps_col.rolling(window=4, min_periods=4).sum()

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register("operating_profit_per_share_ttm", aliases=["operating_profit_per_share_ttm", "每股营业利润TTM"])
class OperatingProfitPerShareTTMFactor(FactorBase):
    name = "operating_profit_per_share_ttm"
    category = "financial"
    description = "每股营业利润TTM = 营业利润TTM / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        total_shares = _get_col(income, ["total_shares", "总股本", "期末总股本"])

        if op_profit is None or total_shares is None:
            return pd.Series(dtype=float)

        op_profit_ttm = op_profit.rolling(window=4, min_periods=4).sum()
        result = safe_divide(op_profit_ttm, total_shares)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register("cash_and_equivalents_per_share", aliases=["cash_and_equivalents_per_share", "每股货币资金"])
class CashAndEquivalentsPerShareFactor(FactorBase):
    name = "cash_and_equivalents_per_share"
    category = "financial"
    description = "每股货币资金 = 货币资金 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        cash = _get_col(balance, ["cash_and_equivalents", "货币资金"])
        total_shares = _get_col(balance, ["total_shares", "总股本", "期末总股本"])

        if cash is None or total_shares is None:
            return pd.Series(dtype=float)

        result = safe_divide(cash, total_shares)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


__all__ = [
    "EPSFactor",
    "NetAssetsPerShareFactor",
    "ROEPctFactor",
    "ROAPctFactor",
    "NetProfitMarginPctFactor",
    "GrossProfitMarginPctFactor",
    "IncNetProfitYOYFactor",
    "IncRevenueYOYFactor",
    "IncTotalRevenueYOYFactor",
    "IncOpProfitYOYFactor",
    "IncReturnFactor",
    "OCFTOOpProfitFactor",
    "OCFTORevenueFactor",
    "AdjustedProfitFactor",
    "EBITFactor",
    "EBITDAFactor",
    "NetProfitTTMFactor",
    "OperatingProfitTTMFactor",
    "EPSTTMFactor",
    "OperatingProfitPerShareTTMFactor",
    "CashAndEquivalentsPerShareFactor",
]
