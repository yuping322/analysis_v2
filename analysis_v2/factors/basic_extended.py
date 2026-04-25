"""
基础因子扩展、成长因子扩展、每股因子扩展模块

实现聚宽基础类因子、成长因子扩展、每股因子扩展：

TTM类基础因子（过去4季度求和）:
- net_working_capital              净运营资本
- total_operating_revenue_ttm      营业总收入TTM
- operating_profit_ttm             营业利润TTM
- net_operate_cash_flow_ttm        经营活动现金流量净额TTM
- operating_revenue_ttm            营业收入TTM
- sale_expense_ttm                 销售费用TTM
- gross_profit_ttm                 毛利TTM
- total_operating_cost_ttm         营业总成本TTM
- non_operating_net_profit_ttm     营业外收支净额TTM
- net_invest_cash_flow_ttm         投资活动现金流量净额TTM
- financial_expense_ttm            财务费用TTM
- administration_expense_ttm       管理费用TTM
- net_interest_expense             净利息费用
- value_change_profit_ttm          价值变动净收益TTM
- total_profit_ttm                 利润总额TTM
- net_finance_cash_flow_ttm        筹资活动现金流量净额TTM
- net_profit_ttm                   净利润TTM
- OperateNetIncome                 经营活动净收益
- EBITDA                           息税折旧摊销前利润
- asset_impairment_loss_ttm        资产减值损失TTM
- np_parent_company_owners_ttm     归属于母公司股东的净利润TTM
- operating_cost_ttm               营业成本TTM
- non_recurring_gain_loss          非经常性损益
- goods_sale_and_service_render_cash_ttm  销售商品提供劳务收到的现金

资产负债类:
- interest_carry_current_liability   带息流动负债
- interest_free_current_liability    无息流动负债
- EBIT                               息税前利润
- net_debt                           净债务
- retained_earnings                  留存收益
- operating_assets                   经营性资产
- financial_assets                   金融资产
- operating_liability                经营性负债
- financial_liability                金融负债

估值比率类:
- cash_flow_to_price_ratio           现金流市值比
- sales_to_price_ratio               营收市值比

成长因子扩展:
- total_asset_growth_rate            总资产增长率
- net_operate_cashflow_growth_rate   经营活动现金流量净额增长率
- total_profit_growth_rate           利润总额增长率
- financing_cash_growth_rate         筹资活动现金流量净额增长率
- net_asset_growth_rate              净资产增长率
- PEG                                市盈率相对盈利增长比率

每股因子扩展:
- total_operating_revenue_per_share_ttm  每股营业总收入TTM
- cash_and_equivalents_per_share       每股现金及现金等价物余额
- surplus_reserve_fund_per_share       每股盈余公积金
- retained_profit_per_share            每股未分配利润
- operating_revenue_per_share_ttm      每股营业收入TTM
- net_asset_per_share                  每股净资产
- total_operating_revenue_per_share    每股营业总收入
- retained_earnings_per_share          每股留存收益
- operating_revenue_per_share          每股营业收入
- net_operate_cash_flow_per_share      每股经营活动产生的现金流量净额
- operating_profit_per_share_ttm       每股营业利润TTM
- eps_ttm                              每股收益TTM
- cashflow_per_share_ttm               每股现金流量净额
- operating_profit_per_share           每股营业利润
- capital_reserve_fund_per_share       每股资本公积金

数据通过 AbstractDataSource 抽象接口获取：
- get_financial(table="income"/"balance"/"cashflow") → 财务报表
- get_valuation() → 估值数据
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


def _calc_ttm(series: pd.Series) -> pd.Series:
    """计算TTM：过去4个季度滚动求和。"""
    return series.rolling(window=4, min_periods=4).sum()


def _get_total_shares(income: pd.DataFrame, balance: pd.DataFrame) -> Optional[pd.Series]:
    """获取总股本，优先从利润表获取，回退资产负债表。"""
    shares = _get_col(income, ["total_shares", "总股本", "期末总股本"])
    if shares is None:
        shares = _get_col(balance, ["total_shares", "总股本", "期末总股本"])
    return shares


# ============================================================================
# TTM 类基础因子
# ============================================================================

@FactorRegistry.register("net_working_capital", aliases=["净运营资本"])
class NetWorkingCapitalFactor(FactorBase):
    name = "net_working_capital"
    category = "basic"
    description = "净运营资本 = 流动资产 - 流动负债"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        current_assets = _get_col(balance, ["total_current_assets", "流动资产合计", "流动资产"])
        current_liabilities = _get_col(balance, ["total_current_liability", "流动负债合计", "流动负债"])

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


@FactorRegistry.register("total_operating_revenue_ttm", aliases=["营业总收入TTM"])
class TotalOperatingRevenueTTMFactor(FactorBase):
    name = "total_operating_revenue_ttm"
    category = "basic"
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

        series = _calc_ttm(revenue)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("operating_profit_ttm", aliases=["营业利润TTM"])
class OperatingProfitTTMFactor(FactorBase):
    name = "operating_profit_ttm"
    category = "basic"
    description = "营业利润TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            return pd.Series(dtype=float)

        series = _calc_ttm(op_profit)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("net_operate_cash_flow_ttm", aliases=["经营活动现金流量净额TTM"])
class NetOperateCashFlowTTMFactor(FactorBase):
    name = "net_operate_cash_flow_ttm"
    category = "basic"
    description = "经营活动现金流量净额TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        if cashflow.empty:
            return pd.Series(dtype=float)

        ocf = _get_col(cashflow, [
            "经营活动产生的现金流量净额",
            "net_operate_cash_flow",
            "经营活动现金流量净额",
            "operating_cash_flow",
        ])
        if ocf is None:
            return pd.Series(dtype=float)

        series = _calc_ttm(ocf)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("operating_revenue_ttm", aliases=["营业收入TTM"])
class OperatingRevenueTTMFactor(FactorBase):
    name = "operating_revenue_ttm"
    category = "basic"
    description = "营业收入TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            revenue = _get_col(income, ["total_revenue", "营业总收入"])
        if revenue is None:
            return pd.Series(dtype=float)

        series = _calc_ttm(revenue)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("sale_expense_ttm", aliases=["销售费用TTM"])
class SaleExpenseTTMFactor(FactorBase):
    name = "sale_expense_ttm"
    category = "basic"
    description = "销售费用TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        expense = _get_col(income, ["sale_expense", "销售费用"])
        if expense is None:
            return pd.Series(dtype=float)

        series = _calc_ttm(expense)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("gross_profit_ttm", aliases=["毛利TTM"])
class GrossProfitTTMFactor(FactorBase):
    name = "gross_profit_ttm"
    category = "basic"
    description = "毛利TTM = (营业收入 - 营业成本) 过去4季度求和"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            revenue = _get_col(income, ["total_revenue", "营业总收入"])
        cost = _get_col(income, ["operating_cost", "营业成本"])

        if revenue is None or cost is None:
            return pd.Series(dtype=float)

        gross_profit = revenue - cost
        series = _calc_ttm(gross_profit)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("total_operating_cost_ttm", aliases=["营业总成本TTM"])
class TotalOperatingCostTTMFactor(FactorBase):
    name = "total_operating_cost_ttm"
    category = "basic"
    description = "营业总成本TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        total_cost = _get_col(income, ["营业总成本", "total_operating_cost"])
        if total_cost is None:
            return pd.Series(dtype=float)

        series = _calc_ttm(total_cost)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("non_operating_net_profit_ttm", aliases=["营业外收支净额TTM"])
class NonOperatingNetProfitTTMFactor(FactorBase):
    name = "non_operating_net_profit_ttm"
    category = "basic"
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

        series = _calc_ttm(non_op)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("net_invest_cash_flow_ttm", aliases=["投资活动现金流量净额TTM"])
class NetInvestCashFlowTTMFactor(FactorBase):
    name = "net_invest_cash_flow_ttm"
    category = "basic"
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

        series = _calc_ttm(icf)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("financial_expense_ttm", aliases=["财务费用TTM"])
class FinancialExpenseTTMFactor(FactorBase):
    name = "financial_expense_ttm"
    category = "basic"
    description = "财务费用TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        expense = _get_col(income, ["financial_expense", "财务费用"])
        if expense is None:
            return pd.Series(dtype=float)

        series = _calc_ttm(expense)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("administration_expense_ttm", aliases=["管理费用TTM"])
class AdministrationExpenseTTMFactor(FactorBase):
    name = "administration_expense_ttm"
    category = "basic"
    description = "管理费用TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        expense = _get_col(income, ["admin_expense", "管理费用"])
        if expense is None:
            return pd.Series(dtype=float)

        series = _calc_ttm(expense)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("net_interest_expense", aliases=["净利息费用"])
class NetInterestExpenseFactor(FactorBase):
    name = "net_interest_expense"
    category = "basic"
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


@FactorRegistry.register("value_change_profit_ttm", aliases=["价值变动净收益TTM"])
class ValueChangeProfitTTMFactor(FactorBase):
    name = "value_change_profit_ttm"
    category = "basic"
    description = "价值变动净收益TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        vcp = _get_col(income, ["value_change_profit", "价值变动净收益", "公允价值变动收益"])
        if vcp is None:
            return pd.Series(dtype=float)

        series = _calc_ttm(vcp)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("total_profit_ttm", aliases=["利润总额TTM"])
class TotalProfitTTMFactor(FactorBase):
    name = "total_profit_ttm"
    category = "basic"
    description = "利润总额TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        total_profit = _get_col(income, ["total_profit", "利润总额"])
        if total_profit is None:
            return pd.Series(dtype=float)

        series = _calc_ttm(total_profit)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("net_finance_cash_flow_ttm", aliases=["筹资活动现金流量净额TTM"])
class NetFinanceCashFlowTTMFactor(FactorBase):
    name = "net_finance_cash_flow_ttm"
    category = "basic"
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

        series = _calc_ttm(fcf)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("net_profit_ttm", aliases=["净利润TTM"])
class NetProfitTTMFactor(FactorBase):
    name = "net_profit_ttm"
    category = "basic"
    description = "净利润TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        if net_profit is None:
            return pd.Series(dtype=float)

        series = _calc_ttm(net_profit)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("OperateNetIncome", aliases=["经营活动净收益"])
class OperateNetIncomeFactor(FactorBase):
    name = "OperateNetIncome"
    category = "basic"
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


@FactorRegistry.register("EBITDA", aliases=["息税折旧摊销前利润"])
class EBITDAFactor(FactorBase):
    name = "EBITDA"
    category = "basic"
    description = "息税折旧摊销前利润 = 净利润 + 所得税 + 财务费用 + 折旧 + 摊销"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        income_tax = _get_col(income, ["income_tax", "所得税费用"])
        financial_expense = _get_col(income, ["financial_expense", "财务费用"])

        if net_profit is None:
            return pd.Series(dtype=float)

        eb = net_profit.copy()
        if income_tax is not None:
            eb = eb + income_tax
        if financial_expense is not None:
            eb = eb + financial_expense

        cashflow = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        if not cashflow.empty:
            depreciation = _get_col(cashflow, ["固定资产折旧", "fixed_assets_depreciation", "折旧"])
            amortization = _get_col(cashflow, ["无形资产摊销", "intangible_assets_amortization", "摊销"])
            if depreciation is not None:
                eb = eb + depreciation
            if amortization is not None:
                eb = eb + amortization

        series = eb

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("asset_impairment_loss_ttm", aliases=["资产减值损失TTM"])
class AssetImpairmentLossTTMFactor(FactorBase):
    name = "asset_impairment_loss_ttm"
    category = "basic"
    description = "资产减值损失TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        ail = _get_col(income, ["asset_impairment_loss", "资产减值损失"])
        if ail is None:
            return pd.Series(dtype=float)

        series = _calc_ttm(ail)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("np_parent_company_owners_ttm", aliases=["归属于母公司股东的净利润TTM"])
class NpParentCompanyOwnersTTMFactor(FactorBase):
    name = "np_parent_company_owners_ttm"
    category = "basic"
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

        series = _calc_ttm(np_parent)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("operating_cost_ttm", aliases=["营业成本TTM"])
class OperatingCostTTMFactor(FactorBase):
    name = "operating_cost_ttm"
    category = "basic"
    description = "营业成本TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        cost = _get_col(income, ["operating_cost", "营业成本"])
        if cost is None:
            return pd.Series(dtype=float)

        series = _calc_ttm(cost)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("non_recurring_gain_loss", aliases=["非经常性损益"])
class NonRecurringGainLossFactor(FactorBase):
    name = "non_recurring_gain_loss"
    category = "basic"
    description = "非经常性损益 = 归母净利润 - 扣非净利润"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        np_parent = _get_col(income, ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润"])
        if np_parent is None:
            np_parent = _get_col(income, ["net_profit", "净利润"])

        deducted = _get_col(income, [
            "扣除非经常性损益后的净利润",
            "deducted_net_profit",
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


@FactorRegistry.register("goods_sale_and_service_render_cash_ttm", aliases=["销售商品提供劳务收到的现金TTM"])
class GoodsSaleServiceRenderCashTTMFactor(FactorBase):
    name = "goods_sale_and_service_render_cash_ttm"
    category = "basic"
    description = "销售商品提供劳务收到的现金TTM（过去4季度求和）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        if cashflow.empty:
            return pd.Series(dtype=float)

        gssrc = _get_col(cashflow, [
            "销售商品、提供劳务收到的现金",
            "goods_sale_and_service_render_cash",
            "销售商品提供劳务收到的现金",
        ])
        if gssrc is None:
            return pd.Series(dtype=float)

        series = _calc_ttm(gssrc)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


# ============================================================================
# 资产负债类因子
# ============================================================================

@FactorRegistry.register("interest_free_current_liability", aliases=["无息流动负债"])
class InterestFreeCurrentLiabilityFactor(FactorBase):
    name = "interest_free_current_liability"
    category = "basic"
    description = "无息流动负债 = 应付票据+应付账款+预收账款+应交税费+应付利息+其他应付款+其他流动负债"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        components = []
        for candidates in [
            ["notes_payable", "应付票据"],
            ["accounts_payable", "应付账款"],
            ["advance_pe received", "预收账款", "contract_liability", "合同负债"],
            ["taxes_payable", "应交税费"],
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


@FactorRegistry.register("interest_carry_current_liability", aliases=["带息流动负债"])
class InterestCarryCurrentLiabilityFactor(FactorBase):
    name = "interest_carry_current_liability"
    category = "basic"
    description = "带息流动负债 = 流动负债合计 - 无息流动负债"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        current_liability = _get_col(balance, ["total_current_liability", "流动负债合计", "流动负债"])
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


@FactorRegistry.register("EBIT", aliases=["息税前利润"])
class EBITFactor(FactorBase):
    name = "EBIT"
    category = "basic"
    description = "息税前利润 = 净利润 + 所得税 + 财务费用"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        income_tax = _get_col(income, ["income_tax", "所得税费用"])
        financial_expense = _get_col(income, ["financial_expense", "财务费用"])

        if net_profit is None:
            return pd.Series(dtype=float)

        series = net_profit.copy()
        if income_tax is not None:
            series = series + income_tax
        if financial_expense is not None:
            series = series + financial_expense

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("net_debt", aliases=["净债务"])
class NetDebtFactor(FactorBase):
    name = "net_debt"
    category = "basic"
    description = "净债务 = 总债务 - 期末现金及现金等价物余额"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        short_term_loan = _get_col(balance, ["short_term_loan", "短期借款"])
        long_term_loan = _get_col(balance, ["long_term_loan", "长期借款"])
        bonds_payable = _get_col(balance, ["bonds_payable", "应付债券"])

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

        cash = _get_col(balance, ["monetary_fund", "货币资金"])
        if cash is None:
            cash = _get_col(balance, ["cash_and_equivalents", "期末现金及现金等价物余额"])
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


@FactorRegistry.register("retained_earnings", aliases=["留存收益"])
class RetainedEarningsFactor(FactorBase):
    name = "retained_earnings"
    category = "basic"
    description = "留存收益 = 盈余公积金 + 未分配利润"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        surplus_reserve = _get_col(balance, ["surplus_reserve_fund", "盈余公积金"])
        undistributed_profit = _get_col(balance, ["undistributed_profit", "未分配利润"])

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


@FactorRegistry.register("financial_assets", aliases=["金融资产"])
class FinancialAssetsFactor(FactorBase):
    name = "financial_assets"
    category = "basic"
    description = "金融资产 = 货币资金 + 交易性金融资产 + 应收票据 + 应收利息 + 应收股利 + 可供出售金融资产 + 持有至到期投资"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        components = []
        for candidates in [
            ["monetary_fund", "货币资金"],
            ["trading_financial_assets", "交易性金融资产"],
            ["notes_receivable", "应收票据"],
            ["interest_receivable", "应收利息"],
            ["dividends_receivable", "应收股利"],
            ["available_for_sale_financial_assets", "可供出售金融资产"],
            ["held_to_maturity_investments", "持有至到期投资"],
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


@FactorRegistry.register("operating_assets", aliases=["经营性资产"])
class OperatingAssetsFactor(FactorBase):
    name = "operating_assets"
    category = "basic"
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


@FactorRegistry.register("financial_liability", aliases=["金融负债"])
class FinancialLiabilityFactor(FactorBase):
    name = "financial_liability"
    category = "basic"
    description = "金融负债 = (流动负债合计-无息流动负债)+(长期借款+应付债券)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance.empty:
            return pd.Series(dtype=float)

        current_liability = _get_col(balance, ["total_current_liability", "流动负债合计", "流动负债"])
        if current_liability is None:
            return pd.Series(dtype=float)

        ifcl_factor = FactorRegistry.get("interest_free_current_liability")
        if ifcl_factor is None:
            return pd.Series(dtype=float)

        ifcl = ifcl_factor.compute(symbol, end_date=None, **kwargs)

        long_term_loan = _get_col(balance, ["long_term_loan", "长期借款"])
        bonds_payable = _get_col(balance, ["bonds_payable", "应付债券"])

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


@FactorRegistry.register("operating_liability", aliases=["经营性负债"])
class OperatingLiabilityFactor(FactorBase):
    name = "operating_liability"
    category = "basic"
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

@FactorRegistry.register("cash_flow_to_price_ratio", aliases=["现金流市值比"])
class CashFlowToPriceRatioFactor(FactorBase):
    name = "cash_flow_to_price_ratio"
    category = "basic"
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


@FactorRegistry.register("sales_to_price_ratio", aliases=["营收市值比"])
class SalesToPriceRatioFactor(FactorBase):
    name = "sales_to_price_ratio"
    category = "basic"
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

@FactorRegistry.register("total_asset_growth_rate", aliases=["总资产增长率"])
class TotalAssetGrowthRateFactor(FactorBase):
    name = "total_asset_growth_rate"
    category = "growth"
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


@FactorRegistry.register("net_operate_cashflow_growth_rate", aliases=["经营活动现金流量净额增长率"])
class NetOperateCashflowGrowthRateFactor(FactorBase):
    name = "net_operate_cashflow_growth_rate"
    category = "growth"
    description = "经营活动现金流量净额增长率 = (今年OCF_TTM / 去年OCF_TTM) - 1"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        ocf_ttm_factor = FactorRegistry.get("net_operate_cash_flow_ttm")
        if ocf_ttm_factor is None:
            return pd.Series(dtype=float)

        ocf_ttm = ocf_ttm_factor.compute(symbol, end_date=None, **kwargs)
        if ocf_ttm.empty:
            return pd.Series(dtype=float)

        series = safe_divide(ocf_ttm, ocf_ttm.shift(4)) - 1

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("total_profit_growth_rate", aliases=["利润总额增长率"])
class TotalProfitGrowthRateFactor(FactorBase):
    name = "total_profit_growth_rate"
    category = "growth"
    description = "利润总额增长率 = (今年利润总额TTM / 去年利润总额TTM) - 1"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        tp_ttm_factor = FactorRegistry.get("total_profit_ttm")
        if tp_ttm_factor is None:
            return pd.Series(dtype=float)

        tp_ttm = tp_ttm_factor.compute(symbol, end_date=None, **kwargs)
        if tp_ttm.empty:
            return pd.Series(dtype=float)

        series = safe_divide(tp_ttm, tp_ttm.shift(4)) - 1

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("financing_cash_growth_rate", aliases=["筹资活动现金流量净额增长率"])
class FinancingCashGrowthRateFactor(FactorBase):
    name = "financing_cash_growth_rate"
    category = "growth"
    description = "筹资活动现金流量净额增长率 = 过去12个月筹资现金流量净额 / 4季度前的12个月筹资现金流量净额 - 1"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        fcf_ttm_factor = FactorRegistry.get("net_finance_cash_flow_ttm")
        if fcf_ttm_factor is None:
            return pd.Series(dtype=float)

        fcf_ttm = fcf_ttm_factor.compute(symbol, end_date=None, **kwargs)
        if fcf_ttm.empty:
            return pd.Series(dtype=float)

        series = safe_divide(fcf_ttm, fcf_ttm.shift(4)) - 1

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("net_asset_growth_rate", aliases=["净资产增长率"])
class NetAssetGrowthRateFactor(FactorBase):
    name = "net_asset_growth_rate"
    category = "growth"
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


@FactorRegistry.register("PEG", aliases=["市盈率相对盈利增长比率"])
class PEGFactor(FactorBase):
    name = "PEG"
    category = "growth"
    description = "市盈率相对盈利增长比率 = PE / (归母公司净利润TTM增长率 * 100)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        valuation = self.data_source.get_valuation(symbol, end_date=end_date)
        if valuation.empty or "pe_ratio" not in valuation.columns:
            return pd.Series(dtype=float)

        pe = valuation["pe_ratio"].astype(float)

        np_parent_ttm_factor = FactorRegistry.get("np_parent_company_owners_ttm")
        if np_parent_ttm_factor is None:
            return pd.Series(dtype=float)

        np_parent_ttm = np_parent_ttm_factor.compute(symbol, end_date=None, **kwargs)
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
        series[~valid] = np.nan

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


# ============================================================================
# 每股因子扩展
# ============================================================================

@FactorRegistry.register("total_operating_revenue_per_share_ttm", aliases=["每股营业总收入TTM"])
class TotalOperatingRevenuePerShareTTMFactor(FactorBase):
    name = "total_operating_revenue_per_share_ttm"
    category = "pershare"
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

        revenue_ttm = _calc_ttm(revenue)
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


@FactorRegistry.register("cash_and_equivalents_per_share", aliases=["每股现金及现金等价物余额"])
class CashAndEquivalentsPerShareFactor(FactorBase):
    name = "cash_and_equivalents_per_share"
    category = "pershare"
    description = "每股现金及现金等价物余额 = 期末现金及现金等价物余额 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")

        if balance.empty:
            return pd.Series(dtype=float)

        cash = _get_col(balance, ["cash_and_equivalents", "期末现金及现金等价物余额"])
        if cash is None:
            cash = _get_col(balance, ["monetary_fund", "货币资金"])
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


@FactorRegistry.register("surplus_reserve_fund_per_share", aliases=["每股盈余公积金"])
class SurplusReserveFundPerShareFactor(FactorBase):
    name = "surplus_reserve_fund_per_share"
    category = "pershare"
    description = "每股盈余公积金 = 盈余公积金 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")

        if balance.empty:
            return pd.Series(dtype=float)

        surplus = _get_col(balance, ["surplus_reserve_fund", "盈余公积金"])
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


@FactorRegistry.register("retained_profit_per_share", aliases=["每股未分配利润"])
class RetainedProfitPerShareFactor(FactorBase):
    name = "retained_profit_per_share"
    category = "pershare"
    description = "每股未分配利润 = 未分配利润 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")

        if balance.empty:
            return pd.Series(dtype=float)

        undistributed = _get_col(balance, ["undistributed_profit", "未分配利润"])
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


@FactorRegistry.register("operating_revenue_per_share_ttm", aliases=["每股营业收入TTM"])
class OperatingRevenuePerShareTTMFactor(FactorBase):
    name = "operating_revenue_per_share_ttm"
    category = "pershare"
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

        revenue_ttm = _calc_ttm(revenue)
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


@FactorRegistry.register("net_asset_per_share", aliases=["每股净资产_pershare"])
class NetAssetPerShareFactor(FactorBase):
    name = "net_asset_per_share"
    category = "pershare"
    description = "每股净资产 = (归属母公司所有者权益合计 - 其他权益工具) / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")

        if balance.empty:
            return pd.Series(dtype=float)

        parent_equity = _get_col(balance, ["parent_company_owners_equity", "归属母公司所有者权益合计"])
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


@FactorRegistry.register("total_operating_revenue_per_share", aliases=["每股营业总收入"])
class TotalOperatingRevenuePerShareFactor(FactorBase):
    name = "total_operating_revenue_per_share"
    category = "pershare"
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


@FactorRegistry.register("retained_earnings_per_share", aliases=["每股留存收益"])
class RetainedEarningsPerShareFactor(FactorBase):
    name = "retained_earnings_per_share"
    category = "pershare"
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


@FactorRegistry.register("operating_profit_per_share_ttm", aliases=["每股营业利润TTM"])
class OperatingProfitPerShareTTMFactor(FactorBase):
    name = "operating_profit_per_share_ttm"
    category = "pershare"
    description = "每股营业利润TTM = 营业利润(TTM) / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            return pd.Series(dtype=float)

        op_profit_ttm = _calc_ttm(op_profit)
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


@FactorRegistry.register("eps_ttm", aliases=["每股收益TTM"])
class EPSTTMFactor(FactorBase):
    name = "eps_ttm"
    category = "pershare"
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

        np_parent_ttm = _calc_ttm(np_parent)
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


@FactorRegistry.register("cashflow_per_share_ttm", aliases=["每股现金流量净额"])
class CashflowPerShareTTMFactor(FactorBase):
    name = "cashflow_per_share_ttm"
    category = "pershare"
    description = "每股现金流量净额 = 现金流量净额(TTM) / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cashflow = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")

        if cashflow.empty:
            return pd.Series(dtype=float)

        net_cashflow = _get_col(cashflow, ["现金及现金等价物净增加额", "net_increase_cash", "现金流量净额"])
        if net_cashflow is None:
            net_cashflow = _get_col(cashflow, [
                "经营活动产生的现金流量净额",
                "net_operate_cash_flow",
                "经营活动现金流量净额",
            ])
        if net_cashflow is None:
            return pd.Series(dtype=float)

        net_cashflow_ttm = _calc_ttm(net_cashflow)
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


@FactorRegistry.register("operating_profit_per_share", aliases=["每股营业利润"])
class OperatingProfitPerShareFactor(FactorBase):
    name = "operating_profit_per_share"
    category = "pershare"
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


@FactorRegistry.register("capital_reserve_fund_per_share", aliases=["每股资本公积金"])
class CapitalReserveFundPerShareFactor(FactorBase):
    name = "capital_reserve_fund_per_share"
    category = "pershare"
    description = "每股资本公积金 = 资本公积金 / 总股本"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")

        if balance.empty:
            return pd.Series(dtype=float)

        capital_reserve = _get_col(balance, ["capital_reserve_fund", "资本公积金", "资本公积"])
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
    "GoodsSaleServiceRenderCashTTMFactor",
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
]
