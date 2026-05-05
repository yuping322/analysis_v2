#!/usr/bin/env python3
"""
财务因子数据检查脚本

检查以下约85个财务因子的数据可用性：
- PEG, EPS, ROE, ROA
- gross_profit_margin, net_profit_margin
- TTM系列因子
- 每股指标
- 周转率等

测试股票: ["000001.XSHE", "600519.XSHG", "000002.XSHE", "600036.XSHG", "000858.XSHE"]
时间范围: 最近1周（2026-04-20 到 2026-04-25）
"""

import sys
import logging
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("financial_check")


FINANCIAL_FACTORS = [
    # === 基础财务指标 ===
    ("eps", "EPS每股收益"),
    ("roe_pct", "ROE净资产收益率%"),
    ("roa_ttm", "ROA总资产收益率TTM"),
    ("gross_profit_margin_pct", "毛利率%"),
    ("net_profit_margin_pct", "净利率%"),
    ("peg", "PEG市盈率相对盈利增长比率"),

    # === TTM 系列 (约20个) ===
    ("net_profit_ttm", "净利润TTM"),
    ("operating_revenue_ttm", "营业收入TTM"),
    ("total_operating_revenue_ttm", "营业总收入TTM"),
    ("operating_profit_ttm", "营业利润TTM"),
    ("total_profit_ttm", "利润总额TTM"),
    ("gross_profit_ttm", "毛利TTM"),
    ("net_operate_cash_flow_ttm", "经营活动净现金流TTM"),
    ("net_invest_cash_flow_ttm", "投资活动现金流量净额TTM"),
    ("net_finance_cash_flow_ttm", "筹资活动现金流量净额TTM"),
    ("sale_expense_ttm", "销售费用TTM"),
    ("admin_expense_ttm", "管理费用TTM"),
    ("financial_expense_ttm", "财务费用TTM"),
    ("total_operating_cost_ttm", "营业总成本TTM"),
    ("operating_cost_ttm", "营业成本TTM"),
    ("non_operating_net_profit_ttm", "营业外收支净额TTM"),
    ("asset_impairment_loss_ttm", "资产减值损失TTM"),
    ("value_change_profit_ttm", "价值变动净收益TTM"),
    ("np_parent_company_owners_ttm", "归母净利润TTM"),
    ("goods_sale_and_service_render_cash_ttm", "销售商品提供劳务收到的现金TTM"),

    # === 每股指标 ===
    ("eps_ttm", "每股收益TTM"),
    ("operating_revenue_per_share", "每股营业收入"),
    ("operating_revenue_per_share_ttm", "每股营业收入TTM"),
    ("total_operating_revenue_per_share", "每股营业总收入"),
    ("total_operating_revenue_per_share_ttm", "每股营业总收入TTM"),
    ("operating_profit_per_share", "每股营业利润"),
    ("operating_profit_per_share_ttm", "每股营业利润TTM"),
    ("net_asset_per_share", "每股净资产"),
    ("net_assets_per_share", "每股净资产(同)"),
    ("retained_profit_per_share", "每股未分配利润"),
    ("retained_earnings_per_share", "每股留存收益"),
    ("surplus_reserve_fund_per_share", "每股盈余公积金"),
    ("capital_reserve_fund_per_share", "每股资本公积金"),
    ("cash_and_equivalents_per_share", "每股现金及现金等价物余额"),
    ("net_operate_cash_flow_per_share", "每股经营现金流"),
    ("cashflow_per_share_ttm", "每股现金流量净额TTM"),
    ("adjusted_profit", "扣非净利润"),
    ("adjusted_profit_per_share", "每股扣非净利润"),
    ("total_operating_cost_per_share", "每股营业总成本"),

    # === 周转率类 ===
    ("account_receivable_turnover", "应收账款周转率"),
    ("accounts_payable_turnover_days", "应付账款周转天数"),
    ("inventory_turnover", "存货周转率"),
    ("inventory_turnover_days", "存货周转天数"),
    ("total_asset_turnover", "总资产周转率"),
    ("operating_cycle", "营业周期"),

    # === 资产负债类 ===
    ("net_working_capital", "净运营资本"),
    ("interest_free_current_liability", "无息流动负债"),
    ("interest_carry_current_liability", "带息流动负债"),
    ("financial_assets", "金融资产"),
    ("financial_liability", "金融负债"),
    ("operating_assets", "经营性资产"),
    ("operating_liability", "经营性负债"),
    ("net_debt", "净债务"),
    ("retained_earnings", "留存收益"),

    # === 估值比率类 ===
    ("cash_flow_to_price_ratio", "现金流市值比"),
    ("sales_to_price_ratio", "营收市值比"),

    # === 成长类 ===
    ("total_asset_growth_rate", "总资产增长率"),
    ("net_asset_growth_rate", "净资产增长率"),
    ("net_operate_cashflow_growth_rate", "经营活动现金流量净额增长率"),
    ("total_profit_growth_rate", "利润总额增长率"),
    ("financing_cash_growth_rate", "筹资活动现金流量净额增长率"),
    ("inc_net_profit_yoy", "净利润同比增长%"),
    ("inc_op_profit_yoy", "营业利润同比增长%"),
    ("inc_revenue_yoy", "营收同比增长%"),
    ("inc_total_revenue_yoy", "营业总收入同比增长%"),
    ("inc_return", "ROE变化"),

    # === 利润率类 ===
    ("gross_income_ratio", "销售毛利率"),
    ("net_profit_ratio", "净利润率"),

    # === ROE/ROA/ROIC ===
    ("roe", "ROE净资产收益率"),
    ("roa_pct", "ROA总资产收益率%"),
    ("roa_ebit_ttm", "ROA_EBIT_TTM"),
    ("roic_ttm", "ROIC投入资本回报率TTM"),
    ("rnoa_ttm", "RNOA净经营资产收益率TTM"),

    # === 现金流比率 ===
    ("ocf_to_op_profit", "经营现金流/营业利润"),
    ("ocf_to_revenue", "经营现金流/营收"),

    # === 其他 ===
    ("ebit", "息税前利润"),
    ("ebitda", "息税折旧摊销前利润"),
    ("net_interest_expense", "净利息费用"),
    ("operate_net_income", "经营活动净收益"),
    ("non_recurring_gain_loss", "非经常性损益"),
]

TEST_SYMBOLS = ["000001.XSHE", "600519.XSHG", "000002.XSHE", "600036.XSHE", "000858.XSHE"]
END_DATE = "2026-04-25"
COUNT = 20


def check_data_source(ds, symbol: str) -> Dict:
    """检查数据源的财务数据可用性"""
    results = {
        "income": {"available": False, "rows": 0, "cols": []},
        "balance": {"available": False, "rows": 0, "cols": []},
        "cashflow": {"available": False, "rows": 0, "cols": []},
        "indicators": {"available": False, "rows": 0, "cols": []},
    }

    try:
        income = ds.get_financial(symbol, table="income", period="quarterly")
        if not income.empty:
            results["income"]["available"] = True
            results["income"]["rows"] = len(income)
            results["income"]["cols"] = list(income.columns)[:10]
    except Exception as e:
        logger.debug(f"Income error for {symbol}: {e}")

    try:
        balance = ds.get_financial(symbol, table="balance", period="quarterly")
        if not balance.empty:
            results["balance"]["available"] = True
            results["balance"]["rows"] = len(balance)
            results["balance"]["cols"] = list(balance.columns)[:10]
    except Exception as e:
        logger.debug(f"Balance error for {symbol}: {e}")

    try:
        cashflow = ds.get_financial(symbol, table="cashflow", period="quarterly")
        if not cashflow.empty:
            results["cashflow"]["available"] = True
            results["cashflow"]["rows"] = len(cashflow)
            results["cashflow"]["cols"] = list(cashflow.columns)[:10]
    except Exception as e:
        logger.debug(f"Cashflow error for {symbol}: {e}")

    try:
        indicators = ds.get_finance_indicators(symbol, end_date=END_DATE)
        if not indicators.empty:
            results["indicators"]["available"] = True
            results["indicators"]["rows"] = len(indicators)
            results["indicators"]["cols"] = list(indicators.columns)[:10]
    except Exception as e:
        logger.debug(f"Indicators error for {symbol}: {e}")

    return results


def check_factor(ds, factor_name: str, symbols: List[str], end_date: str, count: int) -> Tuple[int, int, str]:
    """检查单个因子对多只股票的数据可用性"""
    from analysis_v2.factors import FactorRegistry

    factor = FactorRegistry.get(factor_name)
    if factor is None:
        return 0, 0, f"因子{factor_name}未注册"

    success = 0
    failed = 0
    last_error = ""

    for symbol in symbols:
        try:
            result = factor.compute(symbol=symbol, end_date=end_date, count=count)
            if result is not None and not result.empty:
                success += 1
            else:
                failed += 1
                last_error = "返回空数据"
        except Exception as e:
            failed += 1
            last_error = str(e)[:50]

    return success, failed, last_error


def run_check():
    """执行完整的财务因子检查"""
    print("=" * 80)
    print("财务因子数据检查报告")
    print("=" * 80)
    print(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"测试股票: {TEST_SYMBOLS}")
    print(f"截止日期: {END_DATE}, 回溯: {COUNT} 天")
    print()

    # 获取数据源 (已自动初始化)
    from analysis_v2.data import DataSourceContext

    try:
        ds = DataSourceContext.get_data_source()
        print(f"数据源类型: {type(ds).__name__}")
    except Exception as e:
        print(f"ERROR: 无法初始化数据源: {e}")
        return

    # === 第一步：检查各股票财务数据可用性 ===
    print("\n" + "=" * 80)
    print("一、财务数据可用性检查")
    print("=" * 80)

    for symbol in TEST_SYMBOLS:
        print(f"\n股票: {symbol}")
        results = check_data_source(ds, symbol)
        for table, info in results.items():
            status = "✓" if info["available"] else "✗"
            print(f"  {status} {table}: {info['rows']} 行, 列: {info['cols'][:5]}")

    # === 第二步：检查各因子数据可用性 ===
    print("\n" + "=" * 80)
    print("二、财务因子计算结果检查")
    print("=" * 80)

    # 按类别分组显示
    categories = {
        "基础指标": ["eps", "roe_pct", "roa_ttm", "gross_profit_margin_pct", "net_profit_margin_pct", "peg"],
        "TTM系列": [f for f, _ in FINANCIAL_FACTORS if "_ttm" in f.lower()],
        "每股指标": ["eps_ttm", "operating_revenue_per_share", "net_asset_per_share", "retained_profit_per_share",
                    "surplus_reserve_fund_per_share", "capital_reserve_fund_per_share", "cash_and_equivalents_per_share",
                    "adjusted_profit", "adjusted_profit_per_share"],
        "周转率": ["account_receivable_turnover", "accounts_payable_turnover_days", "inventory_turnover",
                   "total_asset_turnover", "operating_cycle"],
        "资产负债": ["net_working_capital", "interest_free_current_liability", "financial_assets",
                    "financial_liability", "net_debt", "retained_earnings"],
        "估值比率": ["cash_flow_to_price_ratio", "sales_to_price_ratio"],
        "成长类": ["total_asset_growth_rate", "net_asset_growth_rate", "inc_net_profit_yoy",
                  "inc_revenue_yoy", "inc_return"],
        "利润率": ["gross_income_ratio", "net_profit_ratio"],
        "ROE/ROA/ROIC": ["roe", "roa_pct", "roa_ebit_ttm", "roic_ttm", "rnoa_ttm"],
        "现金流比率": ["ocf_to_op_profit", "ocf_to_revenue"],
        "其他": ["ebit", "ebitda", "operate_net_income", "non_recurring_gain_loss"],
    }

    all_success = {}
    all_failed = {}

    for cat_name, factors in categories.items():
        print(f"\n--- {cat_name} ({len(factors)}个) ---")
        cat_success = 0
        cat_failed = 0

        for factor_name in factors:
            # 找到因子描述
            desc = factor_name
            for fn, d in FINANCIAL_FACTORS:
                if fn == factor_name:
                    desc = d
                    break

            success, failed, error = check_factor(ds, factor_name, TEST_SYMBOLS, END_DATE, COUNT)

            if success > 0:
                cat_success += 1
                all_success[factor_name] = f"{success}/{len(TEST_SYMBOLS)} 成功"
                print(f"  ✓ {factor_name}({desc}): {success}/{len(TEST_SYMBOLS)} 成功")
            else:
                cat_failed += 1
                all_failed[factor_name] = error
                print(f"  ✗ {factor_name}({desc}): 失败 - {error}")

        print(f"  小计: {cat_success} 成功, {cat_failed} 失败")

    # === 第三步：汇总报告 ===
    print("\n" + "=" * 80)
    print("三、汇总报告")
    print("=" * 80)

    total_factors = len(all_success) + len(all_failed)
    print(f"\n因子总数: {total_factors}")
    print(f"可用因子: {len(all_success)} ({len(all_success)*100//total_factors}%)")
    print(f"不可用因子: {len(all_failed)} ({len(all_failed)*100//total_factors}%)")

    if all_failed:
        print(f"\n不可用因子详情 ({len(all_failed)} 个):")
        for fn, err in all_failed.items():
            print(f"  - {fn}: {err}")

    # 尝试列出能计算数据的因子
    print(f"\n可用因子列表:")
    for fn, status in sorted(all_success.items()):
        print(f"  ✓ {fn}: {status}")

    return all_success, all_failed


if __name__ == "__main__":
    try:
        success, failed = run_check()
        print("\n检查完成!")
    except Exception as e:
        logger.error(f"检查失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)