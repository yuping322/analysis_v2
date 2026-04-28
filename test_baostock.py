"""Test all BaoStockDataSource interfaces"""
import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

import traceback
import pandas as pd
import baostock as bs

# Login first
bs.login()
print("Logged in to BaoStock")

from analysis_v2.data.baostock_adapter import BaoStockDataSource

ds = BaoStockDataSource()
# Force re-login to use the logged in session
ds._connected = True
ds._bs = bs

results = {}

def test_method(name, result):
    if isinstance(result, pd.DataFrame):
        if result.empty:
            results[name] = f"⚠️ Empty DataFrame"
        else:
            results[name] = f"✅ ({result.shape[0]} rows, {result.shape[1]} cols)"
    elif isinstance(result, dict):
        if not result:
            results[name] = f"⚠️ Empty dict"
        else:
            non_empty = sum(1 for v in result.values() if hasattr(v, 'shape') and v.shape[0] > 0 or (hasattr(v, '__len__') and len(v) > 0))
            results[name] = f"✅ dict with {non_empty}/{len(result)} non-empty"
    elif isinstance(result, list):
        if not result:
            results[name] = f"⚠️ Empty list"
        else:
            results[name] = f"✅ list({len(result)} items)"
    elif isinstance(result, pd.DatetimeIndex):
        if result.empty:
            results[name] = f"⚠️ Empty DatetimeIndex"
        else:
            results[name] = f"✅ DatetimeIndex({len(result)} dates)"
    else:
        results[name] = f"✅ {type(result).__name__}"

print("Testing BaoStockDataSource interfaces...\n")

# 1. 行情数据
print("=== 1. 行情数据 ===")
try:
    r = ds.get_stock_daily("000001.XSHE", start_date="2024-01-01", end_date="2024-01-31")
    test_method("get_stock_daily", r)
except Exception as e:
    results["get_stock_daily"] = f"❌ {e}"

try:
    r = ds.get_stock_daily_batch(["000001.XSHE", "000002.XSHE"], start_date="2024-01-01", end_date="2024-01-10")
    test_method("get_stock_daily_batch", r)
except Exception as e:
    results["get_stock_daily_batch"] = f"❌ {e}"

try:
    r = ds.get_stock_minute("000001.XSHE", "2024-01-15", "5min")
    test_method("get_stock_minute", r)
except Exception as e:
    results["get_stock_minute"] = f"❌ {e}"

try:
    r = ds.get_call_auction("000001.XSHE", "2024-01-15")
    test_method("get_call_auction", r)
except Exception as e:
    results["get_call_auction"] = f"❌ {e}"

# 2. 估值数据
print("\n=== 2. 估值数据 ===")
try:
    r = ds.get_valuation("000001.XSHE", start_date="2024-01-01", end_date="2024-01-31")
    test_method("get_valuation", r)
except Exception as e:
    results["get_valuation"] = f"❌ {e}"

try:
    r = ds.get_valuation_batch(["000001.XSHE", "000002.XSHE"], start_date="2024-01-01", end_date="2024-01-31")
    test_method("get_valuation_batch", r)
except Exception as e:
    results["get_valuation_batch"] = f"❌ {e}"

try:
    r = ds.get_index_valuation("000300.XSHG")
    test_method("get_index_valuation", r)
except Exception as e:
    results["get_index_valuation"] = f"❌ {e}"

# 3. 财务数据
print("\n=== 3. 财务数据 ===")
try:
    r = ds.get_financial("000001.XSHE", "income", "quarterly")
    test_method("get_financial(income)", r)
except Exception as e:
    results["get_financial(income)"] = f"❌ {e}"

try:
    r = ds.get_financial("000001.XSHE", "balance", "quarterly")
    test_method("get_financial(balance)", r)
except Exception as e:
    results["get_financial(balance)"] = f"❌ {e}"

try:
    r = ds.get_financial("000001.XSHE", "cashflow", "quarterly")
    test_method("get_financial(cashflow)", r)
except Exception as e:
    results["get_financial(cashflow)"] = f"❌ {e}"

try:
    r = ds.get_finance_indicators("000001.XSHE")
    test_method("get_finance_indicators", r)
except Exception as e:
    results["get_finance_indicators"] = f"❌ {e}"

try:
    r = ds.get_dividend("000001.XSHE")
    test_method("get_dividend", r)
except Exception as e:
    results["get_dividend"] = f"❌ {e}"

# 4. 指数与行业
print("\n=== 4. 指数与行业 ===")
try:
    r = ds.get_index_daily("000300.XSHG", start_date="2024-01-01", end_date="2024-01-31")
    test_method("get_index_daily", r)
except Exception as e:
    results["get_index_daily"] = f"❌ {e}"

try:
    r = ds.get_index_components("000300.XSHG", "2024-01-15")
    test_method("get_index_components", r)
except Exception as e:
    results["get_index_components"] = f"❌ {e}"

try:
    r = ds.get_industry_daily("银行", start_date="2024-01-01", end_date="2024-01-31")
    test_method("get_industry_daily", r)
except Exception as e:
    results["get_industry_daily"] = f"❌ {e}"

try:
    r = ds.get_industry_list("sw_l1")
    test_method("get_industry_list", r)
except Exception as e:
    results["get_industry_list"] = f"❌ {e}"

try:
    r = ds.get_industry_classification(["000001.XSHE", "000002.XSHE"])
    test_method("get_industry_classification", r)
except Exception as e:
    results["get_industry_classification"] = f"❌ {e}"

# 5. 宏观与情绪
print("\n=== 5. 宏观与情绪 ===")
try:
    r = ds.get_bond_yield()
    test_method("get_bond_yield", r)
except Exception as e:
    results["get_bond_yield"] = f"❌ {e}"

try:
    r = ds.get_market_spot("2024-01-15")
    test_method("get_market_spot", r)
except Exception as e:
    results["get_market_spot"] = f"❌ {e}"

try:
    r = ds.get_money_flow("000001.XSHE")
    test_method("get_money_flow", r)
except Exception as e:
    results["get_money_flow"] = f"❌ {e}"

try:
    r = ds.get_north_money()
    test_method("get_north_money", r)
except Exception as e:
    results["get_north_money"] = f"❌ {e}"

try:
    r = ds.get_north_money_holdings("000001.XSHE")
    test_method("get_north_money_holdings", r)
except Exception as e:
    results["get_north_money_holdings"] = f"❌ {e}"

try:
    r = ds.get_analyst_forecast("000001.XSHE")
    test_method("get_analyst_forecast", r)
except Exception as e:
    results["get_analyst_forecast"] = f"❌ {e}"

try:
    r = ds.get_shareholder_data("000001.XSHE")
    test_method("get_shareholder_data", r)
except Exception as e:
    results["get_shareholder_data"] = f"❌ {e}"

try:
    r = ds.get_macro_indicator("deposit_rate")
    test_method("get_macro_indicator(deposit_rate)", r)
except Exception as e:
    results["get_macro_indicator(deposit_rate)"] = f"❌ {e}"

try:
    r = ds.get_macro_indicator("money_supply")
    test_method("get_macro_indicator(money_supply)", r)
except Exception as e:
    results["get_macro_indicator(money_supply)"] = f"❌ {e}"

# 6. 辅助数据
print("\n=== 6. 辅助数据 ===")
try:
    r = ds.get_trading_calendar(start_date="2024-01-01", end_date="2024-01-31")
    test_method("get_trading_calendar", r)
except Exception as e:
    results["get_trading_calendar"] = f"❌ {e}"

try:
    r = ds.get_stock_info("000001.XSHE")
    test_method("get_stock_info", r)
except Exception as e:
    results["get_stock_info"] = f"❌ {e}"

try:
    r = ds.get_ah_premium("000001.XSHE")
    test_method("get_ah_premium", r)
except Exception as e:
    results["get_ah_premium"] = f"❌ {e}"

try:
    r = ds.get_margin_trading("000001.XSHE")
    test_method("get_margin_trading", r)
except Exception as e:
    results["get_margin_trading"] = f"❌ {e}"

# 7-12. 扩展方法
print("\n=== 7-12. 扩展方法 ===")
try:
    r = ds.get_dragon_tiger_list("2024-01-15")
    test_method("get_dragon_tiger_list", r)
except Exception as e:
    results["get_dragon_tiger_list"] = f"❌ {e}"

try:
    r = ds.get_dragon_tiger_summary("000001.XSHE")
    test_method("get_dragon_tiger_summary", r)
except Exception as e:
    results["get_dragon_tiger_summary"] = f"❌ {e}"

try:
    r = ds.get_limit_up_pool("2024-01-15")
    test_method("get_limit_up_pool", r)
except Exception as e:
    results["get_limit_up_pool"] = f"❌ {e}"

try:
    r = ds.get_limit_down_pool("2024-01-15")
    test_method("get_limit_down_pool", r)
except Exception as e:
    results["get_limit_down_pool"] = f"❌ {e}"

try:
    r = ds.get_limit_stats()
    test_method("get_limit_stats", r)
except Exception as e:
    results["get_limit_stats"] = f"❌ {e}"

try:
    r = ds.get_limit_list("000001.XSHE")
    test_method("get_limit_list", r)
except Exception as e:
    results["get_limit_list"] = f"❌ {e}"

try:
    r = ds.get_block_deal("000001.XSHE")
    test_method("get_block_deal", r)
except Exception as e:
    results["get_block_deal"] = f"❌ {e}"

try:
    r = ds.get_block_deal_summary("2024-01-15")
    test_method("get_block_deal_summary", r)
except Exception as e:
    results["get_block_deal_summary"] = f"❌ {e}"

try:
    r = ds.get_equity_pledge("000001.XSHE")
    test_method("get_equity_pledge", r)
except Exception as e:
    results["get_equity_pledge"] = f"❌ {e}"

try:
    r = ds.get_restricted_release()
    test_method("get_restricted_release", r)
except Exception as e:
    results["get_restricted_release"] = f"❌ {e}"

try:
    r = ds.get_goodwill_data("000001.XSHE")
    test_method("get_goodwill_data", r)
except Exception as e:
    results["get_goodwill_data"] = f"❌ {e}"

try:
    r = ds.get_repurchase_data("000001.XSHE")
    test_method("get_repurchase_data", r)
except Exception as e:
    results["get_repurchase_data"] = f"❌ {e}"

try:
    r = ds.get_performance_forecast("000001.XSHE")
    test_method("get_performance_forecast", r)
except Exception as e:
    results["get_performance_forecast"] = f"❌ {e}"

try:
    r = ds.get_performance_express("000001.XSHE")
    test_method("get_performance_express", r)
except Exception as e:
    results["get_performance_express"] = f"❌ {e}"

try:
    r = ds.get_institutional_research("000001.XSHE")
    test_method("get_institutional_research", r)
except Exception as e:
    results["get_institutional_research"] = f"❌ {e}"

try:
    r = ds.get_concept_list()
    test_method("get_concept_list", r)
except Exception as e:
    results["get_concept_list"] = f"❌ {e}"

try:
    r = ds.get_concept_constituents("test")
    test_method("get_concept_constituents", r)
except Exception as e:
    results["get_concept_constituents"] = f"❌ {e}"

try:
    r = ds.get_stock_industry("000001.XSHE")
    test_method("get_stock_industry", r)
except Exception as e:
    results["get_stock_industry"] = f"❌ {e}"

try:
    r = ds.get_name_history("000001.XSHE")
    test_method("get_name_history", r)
except Exception as e:
    results["get_name_history"] = f"❌ {e}"

try:
    r = ds.get_st_stocks()
    test_method("get_st_stocks", r)
except Exception as e:
    results["get_st_stocks"] = f"❌ {e}"

try:
    r = ds.get_etf_list()
    test_method("get_etf_list", r)
except Exception as e:
    results["get_etf_list"] = f"❌ {e}"

try:
    r = ds.get_etf_hist("510300.XSHG")
    test_method("get_etf_hist", r)
except Exception as e:
    results["get_etf_hist"] = f"❌ {e}"

try:
    r = ds.get_fund_nav("000001.XSHE")
    test_method("get_fund_nav", r)
except Exception as e:
    results["get_fund_nav"] = f"❌ {e}"

try:
    r = ds.get_convert_bond_list()
    test_method("get_convert_bond_list", r)
except Exception as e:
    results["get_convert_bond_list"] = f"❌ {e}"

try:
    r = ds.get_convert_bond_hist("113009.XSHG")
    test_method("get_convert_bond_hist", r)
except Exception as e:
    results["get_convert_bond_hist"] = f"❌ {e}"

try:
    r = ds.get_fund_portfolio("000001.XSHE")
    test_method("get_fund_portfolio", r)
except Exception as e:
    results["get_fund_portfolio"] = f"❌ {e}"

try:
    r = ds.get_lof_list()
    test_method("get_lof_list", r)
except Exception as e:
    results["get_lof_list"] = f"❌ {e}"

try:
    r = ds.get_cpi_data()
    test_method("get_cpi_data", r)
except Exception as e:
    results["get_cpi_data"] = f"❌ {e}"

try:
    r = ds.get_ppi_data()
    test_method("get_ppi_data", r)
except Exception as e:
    results["get_ppi_data"] = f"❌ {e}"

try:
    r = ds.get_pmi_index()
    test_method("get_pmi_index", r)
except Exception as e:
    results["get_pmi_index"] = f"❌ {e}"

try:
    r = ds.get_m2_supply()
    test_method("get_m2_supply", r)
except Exception as e:
    results["get_m2_supply"] = f"❌ {e}"

try:
    r = ds.get_gdp()
    test_method("get_gdp", r)
except Exception as e:
    results["get_gdp"] = f"❌ {e}"

try:
    r = ds.get_gold_price()
    test_method("get_gold_price", r)
except Exception as e:
    results["get_gold_price"] = f"❌ {e}"

try:
    r = ds.get_crude_oil()
    test_method("get_crude_oil", r)
except Exception as e:
    results["get_crude_oil"] = f"❌ {e}"

try:
    r = ds.get_shibor_rate()
    test_method("get_shibor_rate", r)
except Exception as e:
    results["get_shibor_rate"] = f"❌ {e}"

try:
    r = ds.get_social_financing()
    test_method("get_social_financing", r)
except Exception as e:
    results["get_social_financing"] = f"❌ {e}"

try:
    r = ds.get_foreign_trade()
    test_method("get_foreign_trade", r)
except Exception as e:
    results["get_foreign_trade"] = f"❌ {e}"

try:
    r = ds.get_currency_exchange_rate()
    test_method("get_currency_exchange_rate", r)
except Exception as e:
    results["get_currency_exchange_rate"] = f"❌ {e}"

try:
    r = ds.get_macro_series(["cpi", "ppi"])
    test_method("get_macro_series", r)
except Exception as e:
    results["get_macro_series"] = f"❌ {e}"

try:
    r = ds.get_top_shareholders("000001.XSHE")
    test_method("get_top_shareholders", r)
except Exception as e:
    results["get_top_shareholders"] = f"❌ {e}"

try:
    r = ds.get_top10_float_shareholders("000001.XSHE")
    test_method("get_top10_float_shareholders", r)
except Exception as e:
    results["get_top10_float_shareholders"] = f"❌ {e}"

try:
    r = ds.get_institution_holdings("000001.XSHE")
    test_method("get_institution_holdings", r)
except Exception as e:
    results["get_institution_holdings"] = f"❌ {e}"

try:
    r = ds.get_shareholder_changes("000001.XSHE")
    test_method("get_shareholder_changes", r)
except Exception as e:
    results["get_shareholder_changes"] = f"❌ {e}"

bs.logout()

# Print results
print("\n" + "="*60)
print("RESULTS")
print("="*60)
for name, result in sorted(results.items()):
    print(f"{name}: {result}")

print(f"\nTotal: {len(results)} interfaces tested")