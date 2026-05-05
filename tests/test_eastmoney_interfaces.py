#!/usr/bin/env python3
"""Test all EastMoneyDataSource interfaces."""

import warnings
warnings.filterwarnings('ignore')
import time
import sys

from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource
import pandas as pd

def check_interface(name, call_fn, expected_type=None):
    """Test a single interface and return status."""
    try:
        result = call_fn()
        if isinstance(result, pd.DataFrame):
            if result.empty:
                return "⚠️ Empty", "(0, 0)"
            return "✅", f"({len(result)}, {len(result.columns)})"
        elif isinstance(result, list):
            if len(result) == 0:
                return "⚠️ Empty", f"([])"
            return "✅", f"({len(result)} items)"
        elif isinstance(result, dict):
            if len(result) == 0:
                return "⚠️ Empty", "{}"
            first_key = next(iter(result))
            first_val = result[first_key]
            if isinstance(first_val, pd.DataFrame):
                return "✅", f"(dict with {len(result)} keys, first has {len(first_val)} rows)"
            return "✅", f"(dict with {len(result)} keys)"
        elif isinstance(result, str):
            return "✅", f'"{result[:30]}..."' if len(result) > 30 else f'"{result}"'
        elif result is None or (isinstance(result, (pd.DatetimeIndex, )) and len(result) == 0):
            return "⚠️ Empty", str(type(result).__name__)
        else:
            return "✅", str(type(result).__name__)
    except NotImplementedError as e:
        return "❌", str(e)
    except Exception as e:
        err_type = type(e).__name__
        err_msg = str(e)[:80]
        return "❌", f"({err_type}: {err_msg})"

def run_tests():
    ds = EastMoneyDataSource()

    # Determine test parameters
    cal = ds.get_trading_calendar()
    recent_date = cal[-1].strftime('%Y-%m-%d') if len(cal) > 0 else '2025-01-15'
    dragon_date = cal[-5].strftime('%Y-%m-%d') if len(cal) > 5 else recent_date
    month_start = cal[-20].strftime('%Y-%m-%d') if len(cal) > 20 else '2025-12-01'
    month_end = cal[-1].strftime('%Y-%m-%d') if len(cal) > 1 else recent_date

    print(f"Test params: recent={recent_date}, dragon={dragon_date}")
    print()

    results = []

    # Section 1: 行情数据
    print("=" * 70)
    print("1. 行情数据")
    print("=" * 70)

    status, detail = check_interface("get_stock_daily",
        lambda: ds.get_stock_daily("000001.XSHE", count=5))
    print(f"get_stock_daily: {status} {detail}")
    results.append(("get_stock_daily", status, detail))

    status, detail = check_interface("get_stock_daily",
        lambda: ds.get_stock_daily(["000001.XSHE", "000002.XSHE"], count=5))
    print(f"get_stock_daily: {status} {detail}")
    results.append(("get_stock_daily", status, detail))

    status, detail = check_interface("get_stock_minute",
        lambda: ds.get_stock_minute("000001.XSHE", recent_date, "5min"))
    print(f"get_stock_minute: {status} {detail}")
    results.append(("get_stock_minute", status, detail))

    status, detail = check_interface("get_call_auction",
        lambda: ds.get_call_auction("000001.XSHE", recent_date))
    print(f"get_call_auction: {status} {detail}")
    results.append(("get_call_auction", status, detail))

    print()

    # Section 2: 估值数据
    print("=" * 70)
    print("2. 估值数据")
    print("=" * 70)

    status, detail = check_interface("get_valuation",
        lambda: ds.get_valuation("000001.XSHE"))
    print(f"get_valuation: {status} {detail}")
    results.append(("get_valuation", status, detail))

    status, detail = check_interface("get_valuation",
        lambda: ds.get_valuation(["000001.XSHE", "000002.XSHE"]))
    print(f"get_valuation: {status} {detail}")
    results.append(("get_valuation", status, detail))

    status, detail = check_interface("get_index_valuation",
        lambda: ds.get_index_valuation("000300.XSHG"))
    print(f"get_index_valuation: {status} {detail}")
    results.append(("get_index_valuation", status, detail))

    print()

    # Section 3: 财务数据
    print("=" * 70)
    print("3. 财务数据")
    print("=" * 70)

    status, detail = check_interface("get_financial (income)",
        lambda: ds.get_financial("000001.XSHE", "income"))
    print(f"get_financial (income): {status} {detail}")
    results.append(("get_financial", status, detail))

    status, detail = check_interface("get_financial (balance)",
        lambda: ds.get_financial("000001.XSHE", "balance"))
    print(f"get_financial (balance): {status} {detail}")
    results.append(("get_financial (balance)", status, detail))

    status, detail = check_interface("get_finance_indicators",
        lambda: ds.get_finance_indicators("000001.XSHE"))
    print(f"get_finance_indicators: {status} {detail}")
    results.append(("get_finance_indicators", status, detail))

    status, detail = check_interface("get_dividend",
        lambda: ds.get_dividend("000001.XSHE"))
    print(f"get_dividend: {status} {detail}")
    results.append(("get_dividend", status, detail))

    print()

    # Section 4: 指数与行业
    print("=" * 70)
    print("4. 指数与行业")
    print("=" * 70)

    status, detail = check_interface("get_index_daily",
        lambda: ds.get_index_daily("000300.XSHG", count=5))
    print(f"get_index_daily: {status} {detail}")
    results.append(("get_index_daily", status, detail))

    status, detail = check_interface("get_index_components",
        lambda: ds.get_index_components("000300.XSHG", recent_date))
    print(f"get_index_components: {status} {detail}")
    results.append(("get_index_components", status, detail))

    status, detail = check_interface("get_industry_daily",
        lambda: ds.get_industry_daily("银行", start_date="2025-01-01", end_date="2025-01-31"))
    print(f"get_industry_daily: {status} {detail}")
    results.append(("get_industry_daily", status, detail))

    status, detail = check_interface("get_industry_list",
        lambda: ds.get_industry_list("sw_l1"))
    print(f"get_industry_list: {status} {detail}")
    results.append(("get_industry_list", status, detail))

    status, detail = check_interface("get_industry_classification",
        lambda: ds.get_industry_classification(["000001.XSHE", "000002.XSHE"]))
    print(f"get_industry_classification: {status} {detail}")
    results.append(("get_industry_classification", status, detail))

    print()

    # Section 5: 宏观与情绪
    print("=" * 70)
    print("5. 宏观与情绪")
    print("=" * 70)

    status, detail = check_interface("get_bond_yield",
        lambda: ds.get_bond_yield())
    print(f"get_bond_yield: {status} {detail}")
    results.append(("get_bond_yield", status, detail))

    status, detail = check_interface("get_market_spot",
        lambda: ds.get_market_spot(recent_date))
    print(f"get_market_spot: {status} {detail}")
    results.append(("get_market_spot", status, detail))

    status, detail = check_interface("get_money_flow",
        lambda: ds.get_money_flow("000001.XSHE"))
    print(f"get_money_flow: {status} {detail}")
    results.append(("get_money_flow", status, detail))

    status, detail = check_interface("get_north_money",
        lambda: ds.get_north_money())
    print(f"get_north_money: {status} {detail}")
    results.append(("get_north_money", status, detail))

    status, detail = check_interface("get_north_money_holdings",
        lambda: ds.get_north_money_holdings("000001.XSHE"))
    print(f"get_north_money_holdings: {status} {detail}")
    results.append(("get_north_money_holdings", status, detail))

    status, detail = check_interface("get_analyst_forecast",
        lambda: ds.get_analyst_forecast("000001.XSHE"))
    print(f"get_analyst_forecast: {status} {detail}")
    results.append(("get_analyst_forecast", status, detail))

    status, detail = check_interface("get_shareholder_data",
        lambda: ds.get_shareholder_data("000001.XSHE"))
    print(f"get_shareholder_data: {status} {detail}")
    results.append(("get_shareholder_data", status, detail))

    status, detail = check_interface("get_macro_indicator (shibor)",
        lambda: ds.get_macro_indicator("shibor"))
    print(f"get_macro_indicator (shibor): {status} {detail}")
    results.append(("get_macro_indicator", status, detail))

    print()

    # Section 6: 辅助数据
    print("=" * 70)
    print("6. 辅助数据")
    print("=" * 70)

    status, detail = check_interface("get_trading_calendar",
        lambda: ds.get_trading_calendar())
    print(f"get_trading_calendar: {status} {detail}")
    results.append(("get_trading_calendar", status, detail))

    status, detail = check_interface("get_stock_info",
        lambda: ds.get_stock_info("000001.XSHE"))
    print(f"get_stock_info: {status} {detail}")
    results.append(("get_stock_info", status, detail))

    status, detail = check_interface("get_ah_premium",
        lambda: ds.get_ah_premium("000001.XSHE"))
    print(f"get_ah_premium: {status} {detail}")
    results.append(("get_ah_premium", status, detail))

    status, detail = check_interface("get_margin_trading",
        lambda: ds.get_margin_trading("000001.XSHE", start_date=month_start, end_date=month_end))
    print(f"get_margin_trading: {status} {detail}")
    results.append(("get_margin_trading", status, detail))

    print()

    # Section 7: 交易事件
    print("=" * 70)
    print("7. 交易事件")
    print("=" * 70)

    status, detail = check_interface("get_dragon_tiger_list",
        lambda: ds.get_dragon_tiger_list(dragon_date))
    print(f"get_dragon_tiger_list: {status} {detail}")
    results.append(("get_dragon_tiger_list", status, detail))

    status, detail = check_interface("get_dragon_tiger_summary",
        lambda: ds.get_dragon_tiger_summary("000001.XSHE"))
    print(f"get_dragon_tiger_summary: {status} {detail}")
    results.append(("get_dragon_tiger_summary", status, detail))

    status, detail = check_interface("get_limit_up_pool",
        lambda: ds.get_limit_up_pool(recent_date))
    print(f"get_limit_up_pool: {status} {detail}")
    results.append(("get_limit_up_pool", status, detail))

    status, detail = check_interface("get_limit_down_pool",
        lambda: ds.get_limit_down_pool(recent_date))
    print(f"get_limit_down_pool: {status} {detail}")
    results.append(("get_limit_down_pool", status, detail))

    status, detail = check_interface("get_limit_stats",
        lambda: ds.get_limit_stats())
    print(f"get_limit_stats: {status} {detail}")
    results.append(("get_limit_stats", status, detail))

    status, detail = check_interface("get_limit_list",
        lambda: ds.get_limit_list("000001.XSHE"))
    print(f"get_limit_list: {status} {detail}")
    results.append(("get_limit_list", status, detail))

    status, detail = check_interface("get_block_deal",
        lambda: ds.get_block_deal("000001.XSHE", start_date=month_start, end_date=month_end))
    print(f"get_block_deal: {status} {detail}")
    results.append(("get_block_deal", status, detail))

    status, detail = check_interface("get_block_deal_summary",
        lambda: ds.get_block_deal_summary(recent_date))
    print(f"get_block_deal_summary: {status} {detail}")
    results.append(("get_block_deal_summary", status, detail))

    print()

    # Section 8: 公司事件
    print("=" * 70)
    print("8. 公司事件")
    print("=" * 70)

    status, detail = check_interface("get_equity_pledge",
        lambda: ds.get_equity_pledge("000001.XSHE"))
    print(f"get_equity_pledge: {status} {detail}")
    results.append(("get_equity_pledge", status, detail))

    status, detail = check_interface("get_restricted_release",
        lambda: ds.get_restricted_release(start_date=month_start, end_date=month_end))
    print(f"get_restricted_release: {status} {detail}")
    results.append(("get_restricted_release", status, detail))

    status, detail = check_interface("get_goodwill_data",
        lambda: ds.get_goodwill_data("000001.XSHE"))
    print(f"get_goodwill_data: {status} {detail}")
    results.append(("get_goodwill_data", status, detail))

    status, detail = check_interface("get_repurchase_data",
        lambda: ds.get_repurchase_data("000001.XSHE"))
    print(f"get_repurchase_data: {status} {detail}")
    results.append(("get_repurchase_data", status, detail))

    status, detail = check_interface("get_performance_forecast",
        lambda: ds.get_performance_forecast("000001.XSHE"))
    print(f"get_performance_forecast: {status} {detail}")
    results.append(("get_performance_forecast", status, detail))

    status, detail = check_interface("get_performance_express",
        lambda: ds.get_performance_express("000001.XSHE"))
    print(f"get_performance_express: {status} {detail}")
    results.append(("get_performance_express", status, detail))

    status, detail = check_interface("get_institutional_research",
        lambda: ds.get_institutional_research("000001.XSHE"))
    print(f"get_institutional_research: {status} {detail}")
    results.append(("get_institutional_research", status, detail))

    print()

    # Section 9: 板块与概念
    print("=" * 70)
    print("9. 板块与概念")
    print("=" * 70)

    status, detail = check_interface("get_concept_list",
        lambda: ds.get_concept_list())
    print(f"get_concept_list: {status} {detail}")
    results.append(("get_concept_list", status, detail))

    time.sleep(1)

    status, detail = check_interface("get_concept_constituents",
        lambda: ds.get_concept_constituents("K030"))
    print(f"get_concept_constituents: {status} {detail}")
    results.append(("get_concept_constituents", status, detail))

    status, detail = check_interface("get_stock_industry",
        lambda: ds.get_stock_industry("000001.XSHE"))
    print(f"get_stock_industry: {status} {detail}")
    results.append(("get_stock_industry", status, detail))

    status, detail = check_interface("get_name_history",
        lambda: ds.get_name_history("000001.XSHE"))
    print(f"get_name_history: {status} {detail}")
    results.append(("get_name_history", status, detail))

    status, detail = check_interface("get_st_stocks",
        lambda: ds.get_st_stocks())
    print(f"get_st_stocks: {status} {detail}")
    results.append(("get_st_stocks", status, detail))

    print()

    # Section 10: 基金与可转债
    print("=" * 70)
    print("10. 基金与可转债")
    print("=" * 70)

    status, detail = check_interface("get_etf_list",
        lambda: ds.get_etf_list())
    print(f"get_etf_list: {status} {detail}")
    results.append(("get_etf_list", status, detail))

    time.sleep(0.5)

    status, detail = check_interface("get_etf_hist",
        lambda: ds.get_etf_hist("510300.XSHG", start_date="2025-01-01", end_date="2025-01-31"))
    print(f"get_etf_hist: {status} {detail}")
    results.append(("get_etf_hist", status, detail))

    status, detail = check_interface("get_fund_nav",
        lambda: ds.get_fund_nav("000001.XSHG"))
    print(f"get_fund_nav: {status} {detail}")
    results.append(("get_fund_nav", status, detail))

    status, detail = check_interface("get_convert_bond_list",
        lambda: ds.get_convert_bond_list())
    print(f"get_convert_bond_list: {status} {detail}")
    results.append(("get_convert_bond_list", status, detail))

    status, detail = check_interface("get_convert_bond_hist",
        lambda: ds.get_convert_bond_hist("113009.XSHE"))
    print(f"get_convert_bond_hist: {status} {detail}")
    results.append(("get_convert_bond_hist", status, detail))

    status, detail = check_interface("get_fund_portfolio",
        lambda: ds.get_fund_portfolio("000001"))
    print(f"get_fund_portfolio: {status} {detail}")
    results.append(("get_fund_portfolio", status, detail))

    status, detail = check_interface("get_lof_list",
        lambda: ds.get_lof_list())
    print(f"get_lof_list: {status} {detail}")
    results.append(("get_lof_list", status, detail))

    print()

    # Section 11: 宏观扩展
    print("=" * 70)
    print("11. 宏观扩展")
    print("=" * 70)

    status, detail = check_interface("get_cpi_data",
        lambda: ds.get_cpi_data())
    print(f"get_cpi_data: {status} {detail}")
    results.append(("get_cpi_data", status, detail))

    status, detail = check_interface("get_ppi_data",
        lambda: ds.get_ppi_data())
    print(f"get_ppi_data: {status} {detail}")
    results.append(("get_ppi_data", status, detail))

    status, detail = check_interface("get_pmi_index",
        lambda: ds.get_pmi_index())
    print(f"get_pmi_index: {status} {detail}")
    results.append(("get_pmi_index", status, detail))

    status, detail = check_interface("get_gdp",
        lambda: ds.get_gdp())
    print(f"get_gdp: {status} {detail}")
    results.append(("get_gdp", status, detail))

    status, detail = check_interface("get_m2_supply",
        lambda: ds.get_m2_supply())
    print(f"get_m2_supply: {status} {detail}")
    results.append(("get_m2_supply", status, detail))

    status, detail = check_interface("get_gold_price",
        lambda: ds.get_gold_price())
    print(f"get_gold_price: {status} {detail}")
    results.append(("get_gold_price", status, detail))

    status, detail = check_interface("get_crude_oil",
        lambda: ds.get_crude_oil())
    print(f"get_crude_oil: {status} {detail}")
    results.append(("get_crude_oil", status, detail))

    status, detail = check_interface("get_shibor_rate",
        lambda: ds.get_shibor_rate())
    print(f"get_shibor_rate: {status} {detail}")
    results.append(("get_shibor_rate", status, detail))

    status, detail = check_interface("get_social_financing",
        lambda: ds.get_social_financing())
    print(f"get_social_financing: {status} {detail}")
    results.append(("get_social_financing", status, detail))

    status, detail = check_interface("get_foreign_trade",
        lambda: ds.get_foreign_trade())
    print(f"get_foreign_trade: {status} {detail}")
    results.append(("get_foreign_trade", status, detail))

    status, detail = check_interface("get_currency_exchange_rate",
        lambda: ds.get_currency_exchange_rate())
    print(f"get_currency_exchange_rate: {status} {detail}")
    results.append(("get_currency_exchange_rate", status, detail))

    status, detail = check_interface("get_macro_series",
        lambda: ds.get_macro_series(["cpi", "ppi"]))
    print(f"get_macro_series: {status} {detail}")
    results.append(("get_macro_series", status, detail))

    print()

    # Section 12: 股东深度
    print("=" * 70)
    print("12. 股东深度")
    print("=" * 70)

    status, detail = check_interface("get_top_shareholders",
        lambda: ds.get_top_shareholders("000001.XSHE"))
    print(f"get_top_shareholders: {status} {detail}")
    results.append(("get_top_shareholders", status, detail))

    status, detail = check_interface("get_top10_float_shareholders",
        lambda: ds.get_top10_float_shareholders("000001.XSHE"))
    print(f"get_top10_float_shareholders: {status} {detail}")
    results.append(("get_top10_float_shareholders", status, detail))

    status, detail = check_interface("get_institution_holdings",
        lambda: ds.get_institution_holdings("000001.XSHE"))
    print(f"get_institution_holdings: {status} {detail}")
    results.append(("get_institution_holdings", status, detail))

    status, detail = check_interface("get_shareholder_changes",
        lambda: ds.get_shareholder_changes("000001.XSHE"))
    print(f"get_shareholder_changes: {status} {detail}")
    results.append(("get_shareholder_changes", status, detail))

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    success = sum(1 for _, s, _ in results if s == "✅")
    empty = sum(1 for _, s, _ in results if s == "⚠️ Empty")
    failed = sum(1 for _, s, _ in results if s == "❌")

    print(f"Total interfaces tested: {len(results)}")
    print(f"✅ Success: {success}")
    print(f"⚠️  Empty: {empty}")
    print(f"❌  Failed: {failed}")
    print()

    print("DETAILED RESULTS:")
    for name, status, detail in results:
        print(f"{name}: {status} {detail}")

if __name__ == "__main__":
    run_tests()