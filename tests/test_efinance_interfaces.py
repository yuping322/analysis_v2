#!/usr/bin/env python3
"""Test all EFinanceDataSource interfaces"""

import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

import pandas as pd
from analysis_v2.data.efinance_adapter import EFinanceDataSource
import traceback

ds = EFinanceDataSource()

results = []

def test(name, func, *args, **kwargs):
    try:
        result = func(*args, **kwargs)
        if isinstance(result, pd.DataFrame):
            if result.empty:
                return f"⚠️ Empty DataFrame"
            return f"✅ ({len(result)} rows, {len(result.columns)} cols)"
        elif isinstance(result, dict):
            if not result:
                return f"⚠️ Empty dict"
            return f"✅ dict with {len(result)} keys"
        elif isinstance(result, list):
            if not result:
                return f"⚠️ Empty list"
            return f"✅ list with {len(result)} items"
        elif result is None:
            return f"⚠️ None returned"
        else:
            return f"✅ {type(result).__name__}"
    except NotImplementedError as e:
        return f"❌ NotImplementedError"
    except Exception as e:
        return f"❌ {type(e).__name__}: {str(e)[:80]}"

# 1. 行情数据
results.append(("get_stock_daily", test("get_stock_daily", ds.get_stock_daily, "000001.XSHE", count=5)))
results.append(("get_stock_daily_batch", test("get_stock_daily_batch", ds.get_stock_daily_batch, ["000001.XSHE", "000002.XSHE"], count=5)))
results.append(("get_stock_minute", test("get_stock_minute", ds.get_stock_minute, "000001.XSHE", "2024-01-15", "5min")))
results.append(("get_call_auction", test("get_call_auction", ds.get_call_auction, "000001.XSHE", "2024-01-15")))

# 2. 估值数据
results.append(("get_valuation", test("get_valuation", ds.get_valuation, "000001.XSHE")))
results.append(("get_valuation_batch", test("get_valuation_batch", ds.get_valuation_batch, ["000001.XSHE"])))
results.append(("get_index_valuation", test("get_index_valuation", ds.get_index_valuation, "000300.XSHG")))

# 3. 财务数据
results.append(("get_financial", test("get_financial", ds.get_financial, "000001.XSHE", "balance")))
results.append(("get_finance_indicators", test("get_finance_indicators", ds.get_finance_indicators, "000001.XSHE")))
results.append(("get_dividend", test("get_dividend", ds.get_dividend, "000001.XSHE")))

# 4. 指数与行业
results.append(("get_index_daily", test("get_index_daily", ds.get_index_daily, "000300.XSHG", count=5)))
results.append(("get_index_components", test("get_index_components", ds.get_index_components, "000300.XSHG", "2024-01-15")))
results.append(("get_industry_daily", test("get_industry_daily", ds.get_industry_daily, "银行")))
results.append(("get_industry_list", test("get_industry_list", ds.get_industry_list, "sw_l1")))
results.append(("get_industry_classification", test("get_industry_classification", ds.get_industry_classification, ["000001.XSHE"])))

# 5. 宏观与情绪
results.append(("get_bond_yield", test("get_bond_yield", ds.get_bond_yield, "2024-01-01", "2024-01-31")))
results.append(("get_market_spot", test("get_market_spot", ds.get_market_spot, "2024-01-15")))
results.append(("get_money_flow", test("get_money_flow", ds.get_money_flow, "000001.XSHE")))
results.append(("get_north_money", test("get_north_money", ds.get_north_money, "2024-01-01", "2024-01-31")))
results.append(("get_north_money_holdings", test("get_north_money_holdings", ds.get_north_money_holdings, "000001.XSHE")))
results.append(("get_analyst_forecast", test("get_analyst_forecast", ds.get_analyst_forecast, "000001.XSHE")))
results.append(("get_shareholder_data", test("get_shareholder_data", ds.get_shareholder_data, "000001.XSHE")))
results.append(("get_macro_indicator", test("get_macro_indicator", ds.get_macro_indicator, "CPI")))

# 6. 辅助数据
results.append(("get_trading_calendar", test("get_trading_calendar", ds.get_trading_calendar, "2024-01-01", "2024-01-31")))
results.append(("get_stock_info", test("get_stock_info", ds.get_stock_info, "000001.XSHE")))
results.append(("get_ah_premium", test("get_ah_premium", ds.get_ah_premium, "000001.XSHE")))
results.append(("get_margin_trading", test("get_margin_trading", ds.get_margin_trading, "000001.XSHE")))

# 7-12. 扩展方法
results.append(("get_dragon_tiger_list", test("get_dragon_tiger_list", ds.get_dragon_tiger_list, "2024-01-15")))
results.append(("get_dragon_tiger_summary", test("get_dragon_tiger_summary", ds.get_dragon_tiger_summary, "000001.XSHE")))
results.append(("get_limit_up_pool", test("get_limit_up_pool", ds.get_limit_up_pool, "2024-01-15")))
results.append(("get_limit_down_pool", test("get_limit_down_pool", ds.get_limit_down_pool, "2024-01-15")))
results.append(("get_limit_stats", test("get_limit_stats", ds.get_limit_stats, "2024-01-01", "2024-01-31")))
results.append(("get_limit_list", test("get_limit_list", ds.get_limit_list, "000001.XSHE")))
results.append(("get_block_deal", test("get_block_deal", ds.get_block_deal, "000001.XSHE")))
results.append(("get_block_deal_summary", test("get_block_deal_summary", ds.get_block_deal_summary, "2024-01-15")))
results.append(("get_equity_pledge", test("get_equity_pledge", ds.get_equity_pledge, "000001.XSHE")))
results.append(("get_restricted_release", test("get_restricted_release", ds.get_restricted_release, "2024-01-01", "2024-01-31")))
results.append(("get_goodwill_data", test("get_goodwill_data", ds.get_goodwill_data, "000001.XSHE")))
results.append(("get_repurchase_data", test("get_repurchase_data", ds.get_repurchase_data, "000001.XSHE")))
results.append(("get_performance_forecast", test("get_performance_forecast", ds.get_performance_forecast, "000001.XSHE")))
results.append(("get_performance_express", test("get_performance_express", ds.get_performance_express, "000001.XSHE")))
results.append(("get_institutional_research", test("get_institutional_research", ds.get_institutional_research, "000001.XSHE")))
results.append(("get_concept_list", test("get_concept_list", ds.get_concept_list)))
results.append(("get_concept_constituents", test("get_concept_constituents", ds.get_concept_constituents, "AI")))
results.append(("get_stock_industry", test("get_stock_industry", ds.get_stock_industry, "000001.XSHE")))
results.append(("get_name_history", test("get_name_history", ds.get_name_history, "000001.XSHE")))
results.append(("get_st_stocks", test("get_st_stocks", ds.get_st_stocks)))
results.append(("get_etf_list", test("get_etf_list", ds.get_etf_list)))
results.append(("get_etf_hist", test("get_etf_hist", ds.get_etf_hist, "510300.XSHG")))
results.append(("get_fund_nav", test("get_fund_nav", ds.get_fund_nav, "000001.OF")))
results.append(("get_convert_bond_list", test("get_convert_bond_list", ds.get_convert_bond_list)))
results.append(("get_convert_bond_hist", test("get_convert_bond_hist", ds.get_convert_bond_hist, "113009.XSHG")))
results.append(("get_fund_portfolio", test("get_fund_portfolio", ds.get_fund_portfolio, "000001.OF")))
results.append(("get_lof_list", test("get_lof_list", ds.get_lof_list)))
results.append(("get_cpi_data", test("get_cpi_data", ds.get_cpi_data, "2024-01-01", "2024-01-31")))
results.append(("get_ppi_data", test("get_ppi_data", ds.get_ppi_data, "2024-01-01", "2024-01-31")))
results.append(("get_pmi_index", test("get_pmi_index", ds.get_pmi_index, "2024-01-01", "2024-01-31")))
results.append(("get_m2_supply", test("get_m2_supply", ds.get_m2_supply, "2024-01-01", "2024-01-31")))
results.append(("get_gdp", test("get_gdp", ds.get_gdp, "2024-01-01", "2024-01-31")))
results.append(("get_gold_price", test("get_gold_price", ds.get_gold_price, "2024-01-01", "2024-01-31")))
results.append(("get_crude_oil", test("get_crude_oil", ds.get_crude_oil, "2024-01-01", "2024-01-31")))
results.append(("get_shibor_rate", test("get_shibor_rate", ds.get_shibor_rate, "2024-01-01", "2024-01-31")))
results.append(("get_social_financing", test("get_social_financing", ds.get_social_financing, "2024-01-01", "2024-01-31")))
results.append(("get_foreign_trade", test("get_foreign_trade", ds.get_foreign_trade, "2024-01-01", "2024-01-31")))
results.append(("get_currency_exchange_rate", test("get_currency_exchange_rate", ds.get_currency_exchange_rate, "2024-01-01", "2024-01-31")))
results.append(("get_macro_series", test("get_macro_series", ds.get_macro_series, ["CPI"], "2024-01-01", "2024-01-31")))
results.append(("get_top_shareholders", test("get_top_shareholders", ds.get_top_shareholders, "000001.XSHE")))
results.append(("get_top10_float_shareholders", test("get_top10_float_shareholders", ds.get_top10_float_shareholders, "000001.XSHE")))
results.append(("get_institution_holdings", test("get_institution_holdings", ds.get_institution_holdings, "000001.XSHE")))
results.append(("get_shareholder_changes", test("get_shareholder_changes", ds.get_shareholder_changes, "000001.XSHE")))

# Print results
for name, result in results:
    print(f"{name}: {result}")

print(f"\nTotal: {len(results)} interfaces tested")