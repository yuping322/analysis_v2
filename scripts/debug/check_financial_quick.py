#!/usr/bin/env python3
"""
财务因子数据快速检查
"""

import warnings
warnings.filterwarnings('ignore')

import sys
import logging
from typing import Dict, List

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("check")

TEST_SYMBOLS = ["000001.XSHE", "600519.XSHG"]
END_DATE = "2026-04-25"

FACTOR_LIST = [
    ("eps", "EPS每股收益"),
    ("roe_pct", "ROE净资产收益率%"),
    ("roa_ttm", "ROA总资产收益率TTM"),
    ("gross_profit_margin_pct", "毛利率%"),
    ("net_profit_margin_pct", "净利率%"),
    ("peg", "PEG"),
    ("net_profit_ttm", "净利润TTM"),
    ("operating_revenue_ttm", "营业收入TTM"),
    ("operating_profit_ttm", "营业利润TTM"),
    ("total_profit_ttm", "利润总额TTM"),
    ("gross_profit_ttm", "毛利TTM"),
    ("net_operate_cash_flow_ttm", "经营活动净现金流TTM"),
    ("sale_expense_ttm", "销售费用TTM"),
    ("admin_expense_ttm", "管理费用TTM"),
    ("financial_expense_ttm", "财务费用TTM"),
    ("total_operating_cost_ttm", "营业总成本TTM"),
    ("np_parent_company_owners_ttm", "归母净利润TTM"),
    ("eps_ttm", "每股收益TTM"),
    ("operating_revenue_per_share", "每股营业收入"),
    ("operating_revenue_per_share_ttm", "每股营业收入TTM"),
    ("net_asset_per_share", "每股净资产"),
    ("retained_profit_per_share", "每股未分配利润"),
    ("cash_and_equivalents_per_share", "每股现金"),
    ("cashflow_per_share_ttm", "每股现金流量净额TTM"),
    ("account_receivable_turnover", "应收账款周转率"),
    ("accounts_payable_turnover_days", "应付账款周转天数"),
    ("inventory_turnover", "存货周转率"),
    ("total_asset_turnover", "总资产周转率"),
    ("operating_cycle", "营业周期"),
    ("net_working_capital", "净运营资本"),
    ("interest_free_current_liability", "无息流动负债"),
    ("financial_assets", "金融资产"),
    ("net_debt", "净债务"),
    ("retained_earnings", "留存收益"),
    ("cash_flow_to_price_ratio", "现金流市值比"),
    ("sales_to_price_ratio", "营收市值比"),
    ("total_asset_growth_rate", "总资产增长率"),
    ("net_asset_growth_rate", "净资产增长率"),
    ("inc_net_profit_yoy", "净利润同比增长%"),
    ("inc_revenue_yoy", "营收同比增长%"),
    ("gross_income_ratio", "销售毛利率"),
    ("net_profit_ratio", "净利润率"),
    ("roe", "ROE净资产收益率"),
    ("roa_pct", "ROA总资产收益率%"),
    ("roa_ebit_ttm", "ROA_EBIT_TTM"),
    ("roic_ttm", "ROIC投入资本回报率TTM"),
    ("rnoa_ttm", "RNOA净经营资产收益率TTM"),
    ("ocf_to_op_profit", "经营现金流/营业利润"),
    ("ocf_to_revenue", "经营现金流/营收"),
    ("ebit", "息税前利润"),
    ("ebitda", "息税折旧摊销前利润"),
    ("operate_net_income", "经营活动净收益"),
    ("non_recurring_gain_loss", "非经常性损益"),
    ("adjusted_profit", "扣非净利润"),
    ("adjusted_profit_per_share", "每股扣非净利润"),
    ("net_interest_expense", "净利息费用"),
    ("goods_sale_and_service_render_cash_ttm", "销售收现TTM"),
    ("non_operating_net_profit_ttm", "营业外收支净额TTM"),
    ("asset_impairment_loss_ttm", "资产减值损失TTM"),
    ("value_change_profit_ttm", "价值变动净收益TTM"),
    ("net_invest_cash_flow_ttm", "投资活动现金流量净额TTM"),
    ("net_finance_cash_flow_ttm", "筹资活动现金流量净额TTM"),
    ("financing_cash_growth_rate", "筹资活动现金流量净额增长率"),
    ("net_operate_cashflow_growth_rate", "经营活动现金流量净额增长率"),
    ("total_profit_growth_rate", "利润总额增长率"),
    ("inc_op_profit_yoy", "营业利润同比增长%"),
    ("inc_total_revenue_yoy", "营业总收入同比增长%"),
    ("inc_return", "ROE变化"),
    ("surplus_reserve_fund_per_share", "每股盈余公积金"),
    ("capital_reserve_fund_per_share", "每股资本公积金"),
    ("retained_earnings_per_share", "每股留存收益"),
    ("net_operate_cash_flow_per_share", "每股经营现金流"),
    ("operating_profit_per_share", "每股营业利润"),
    ("operating_profit_per_share_ttm", "每股营业利润TTM"),
    ("total_operating_revenue_per_share", "每股营业总收入"),
    ("total_operating_revenue_per_share_ttm", "每股营业总收入TTM"),
    ("total_operating_cost_per_share", "每股营业总成本"),
    ("operating_cost_ttm", "营业成本TTM"),
    ("inventory_turnover_days", "存货周转天数"),
    ("financial_liability", "金融负债"),
    ("operating_assets", "经营性资产"),
    ("operating_liability", "经营性负债"),
    ("interest_carry_current_liability", "带息流动负债"),
]


def main():
    from analysis_v2.data import DataSourceContext
    from analysis_v2.factors import FactorRegistry

    ds = DataSourceContext.get_data_source()
    print(f"数据源: {type(ds).__name__}")

    # 检查财务数据
    print("\n=== 财务数据可用性 ===")
    for symbol in TEST_SYMBOLS:
        income = ds.get_financial(symbol, table="income", period="quarterly")
        balance = ds.get_financial(symbol, table="balance", period="quarterly")
        cashflow = ds.get_financial(symbol, table="cashflow", period="quarterly")
        indicators = ds.get_finance_indicators(symbol, end_date=END_DATE)
        print(f"{symbol}: income={len(income)}行, balance={len(balance)}行, cashflow={len(cashflow)}行, indicators={len(indicators)}行")

    # 检查因子
    print("\n=== 因子计算结果 ===")
    results = {"OK": [], "FAIL": []}

    for factor_name, desc in FACTOR_LIST:
        factor = FactorRegistry.get(factor_name)
        if factor is None:
            results["FAIL"].append(f"{factor_name}: 因子未注册")
            continue

        ok_count = 0
        for symbol in TEST_SYMBOLS:
            try:
                result = factor.compute(symbol=symbol, end_date=END_DATE, count=20)
                if result is not None and not result.empty:
                    ok_count += 1
            except Exception as e:
                pass

        if ok_count > 0:
            results["OK"].append(f"{factor_name}({desc})")
        else:
            results["FAIL"].append(f"{factor_name}({desc})")

    print(f"\n可用因子: {len(results['OK'])}/{len(FACTOR_LIST)}")
    print("\n--- 可用因子 ---")
    for f in results["OK"]:
        print(f"  ✓ {f}")

    print(f"\n--- 不可用因子: {len(results['FAIL'])} ---")
    for f in results["FAIL"]:
        print(f"  ✗ {f}")


if __name__ == "__main__":
    main()