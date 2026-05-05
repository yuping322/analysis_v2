"""Test all AKShareDataSource interfaces with timeouts - optimized

Note: This is a standalone script, not a pytest test module.
Run directly: python tests/test_akshare_interfaces.py
"""
import sys
import signal
import time
from typing import Any, Dict, Tuple

import pandas as pd

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")

from analysis_v2.data.akshare_adapter import AKShareDataSource

import pytest
pytestmark = pytest.mark.skip(reason="Standalone script, not a pytest test module")


class TimeoutError(Exception):
    pass


def timeout_handler(signum, frame):
    raise TimeoutError()


def test_interface(ds, name: str, call_fn, timeout_sec: int = 20):
    """Test a single interface with timeout"""
    try:
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout_sec)
        start = time.time()
        try:
            result = call_fn()
        except TimeoutError:
            signal.alarm(0)
            return "⚠️ Timeout", f"exceeded {timeout_sec}s"
        except Exception as e:
            signal.alarm(0)
            raise
        finally:
            signal.alarm(0)
        
        elapsed = time.time() - start
        
        if result is None:
            return "⚠️ Empty", "returned None"
        
        if isinstance(result, pd.DataFrame):
            if result.empty:
                return "⚠️ Empty", f"DataFrame is empty"
            return "✅", f"({len(result)}, {len(result.columns)}) in {elapsed:.1f}s"
        elif isinstance(result, list):
            if len(result) == 0:
                return "⚠️ Empty", f"list is empty"
            return "✅", f"({len(result)},) in {elapsed:.1f}s"
        elif isinstance(result, dict):
            if len(result) == 0:
                return "⚠️ Empty", f"dict is empty"
            if result and isinstance(list(result.values())[0], pd.DataFrame):
                return "✅", f"dict of {len(result)} DataFrames in {elapsed:.1f}s"
            return "✅", f"({len(result)},) in {elapsed:.1f}s"
        elif isinstance(result, pd.DatetimeIndex):
            return "✅", f"({len(result)},) in {elapsed:.1f}s"
        return "❌", f"unexpected type {type(result).__name__}"
            
    except Exception as e:
        signal.alarm(0)
        return "❌", f"{type(e).__name__}: {str(e)[:60]}"


def main():
    ds = AKShareDataSource()
    results = {}
    
    stock = "000001.XSHE"
    index = "000300.XSHG"
    date_str = "2024-01-15"
    date_str2 = "2024-01-10"
    
    print("Testing AKShareDataSource interfaces (20s timeout each)...")
    print("=" * 80)
    
    interfaces = [
        # Section 1: 行情数据
        ("get_stock_daily", lambda: ds.get_stock_daily(stock, count=5)),
        ("get_stock_daily", lambda: ds.get_stock_daily([stock], count=5)),
        ("get_stock_minute", lambda: ds.get_stock_minute(stock, date_str)),
        ("get_call_auction", lambda: ds.get_call_auction(stock, date_str)),
        
        # Section 2: 估值数据
        ("get_valuation", lambda: ds.get_valuation(stock)),
        ("get_valuation", lambda: ds.get_valuation([stock])),
        ("get_index_valuation", lambda: ds.get_index_valuation(index)),
        
        # Section 3: 财务数据
        ("get_financial_income", lambda: ds.get_financial(stock, "income")),
        ("get_financial_balance", lambda: ds.get_financial(stock, "balance")),
        ("get_financial_cashflow", lambda: ds.get_financial(stock, "cashflow")),
        ("get_finance_indicators", lambda: ds.get_finance_indicators(stock)),
        ("get_dividend", lambda: ds.get_dividend(stock)),
        
        # Section 4: 指数与行业
        ("get_index_daily", lambda: ds.get_index_daily(index, count=5)),
        ("get_index_components", lambda: ds.get_index_components(index, date_str)),
        ("get_industry_daily", lambda: ds.get_industry_daily("银行", start_date="2024-01-01", end_date="2024-01-31")),
        ("get_industry_list", lambda: ds.get_industry_list()),
        ("get_industry_classification", lambda: ds.get_industry_classification([stock])),
        
        # Section 5: 宏观与情绪
        ("get_bond_yield", lambda: ds.get_bond_yield()),
        ("get_market_spot", lambda: ds.get_market_spot(date_str)),
        ("get_money_flow", lambda: ds.get_money_flow(stock)),
        ("get_north_money", lambda: ds.get_north_money()),
        ("get_north_money_holdings", lambda: ds.get_north_money_holdings(stock)),
        ("get_analyst_forecast", lambda: ds.get_analyst_forecast(stock)),
        ("get_shareholder_data", lambda: ds.get_shareholder_data(stock)),
        ("get_macro_indicator_shibor", lambda: ds.get_macro_indicator("shibor")),
        ("get_macro_indicator_cpi", lambda: ds.get_macro_indicator("cpi")),
        ("get_macro_indicator_ppi", lambda: ds.get_macro_indicator("ppi")),
        ("get_macro_indicator_pmi", lambda: ds.get_macro_indicator("pmi")),
        ("get_macro_indicator_m2", lambda: ds.get_macro_indicator("m2")),
        
        # Section 6: 辅助数据
        ("get_trading_calendar", lambda: ds.get_trading_calendar()),
        ("get_stock_info", lambda: ds.get_stock_info(stock)),
        ("get_ah_premium", lambda: ds.get_ah_premium(stock)),
        ("get_margin_trading", lambda: ds.get_margin_trading(stock)),
        
        # Section 7: 交易事件
        ("get_dragon_tiger_list", lambda: ds.get_dragon_tiger_list(date_str)),
        ("get_dragon_tiger_summary", lambda: ds.get_dragon_tiger_summary(stock)),
        ("get_limit_up_pool", lambda: ds.get_limit_up_pool(date_str)),
        ("get_limit_down_pool", lambda: ds.get_limit_down_pool(date_str)),
        ("get_limit_stats", lambda: ds.get_limit_stats()),
        ("get_limit_list", lambda: ds.get_limit_list(stock)),
        ("get_block_deal", lambda: ds.get_block_deal(stock)),
        ("get_block_deal_summary", lambda: ds.get_block_deal_summary(date_str)),
        
        # Section 8: 公司事件
        ("get_equity_pledge", lambda: ds.get_equity_pledge(stock)),
        ("get_restricted_release", lambda: ds.get_restricted_release()),
        ("get_goodwill_data", lambda: ds.get_goodwill_data(stock)),
        ("get_repurchase_data", lambda: ds.get_repurchase_data(stock)),
        ("get_performance_forecast", lambda: ds.get_performance_forecast(stock)),
        ("get_performance_express", lambda: ds.get_performance_express(stock)),
        ("get_institutional_research", lambda: ds.get_institutional_research(stock)),
        
        # Section 9: 板块与概念
        ("get_concept_list", lambda: ds.get_concept_list()),
        ("get_concept_constituents", lambda: ds.get_concept_constituents("人工智能")),
        ("get_stock_industry", lambda: ds.get_stock_industry(stock)),
        ("get_name_history", lambda: ds.get_name_history(stock)),
        ("get_st_stocks", lambda: ds.get_st_stocks()),
        
        # Section 10: 基金与可转债
        ("get_etf_list", lambda: ds.get_etf_list()),
        ("get_etf_hist", lambda: ds.get_etf_hist("510300", start_date="2024-01-01", end_date="2024-01-31")),
        ("get_fund_nav", lambda: ds.get_fund_nav("000001")),
        ("get_convert_bond_list", lambda: ds.get_convert_bond_list()),
        ("get_convert_bond_hist", lambda: ds.get_convert_bond_hist("113050")),
        ("get_fund_portfolio", lambda: ds.get_fund_portfolio("000001")),
        ("get_lof_list", lambda: ds.get_lof_list()),
        
        # Section 11: 宏观扩展
        ("get_cpi_data", lambda: ds.get_cpi_data()),
        ("get_ppi_data", lambda: ds.get_ppi_data()),
        ("get_pmi_index", lambda: ds.get_pmi_index()),
        ("get_m2_supply", lambda: ds.get_m2_supply()),
        ("get_gdp", lambda: ds.get_gdp()),
        ("get_gold_price", lambda: ds.get_gold_price()),
        ("get_crude_oil", lambda: ds.get_crude_oil()),
        ("get_shibor_rate", lambda: ds.get_shibor_rate()),
        ("get_social_financing", lambda: ds.get_social_financing()),
        ("get_foreign_trade", lambda: ds.get_foreign_trade()),
        ("get_currency_exchange_rate", lambda: ds.get_currency_exchange_rate()),
        ("get_macro_series", lambda: ds.get_macro_series(["cpi", "ppi"])),
        
        # Section 12: 股东深度 (these iterate and can be slow)
        ("get_top_shareholders", lambda: ds.get_top_shareholders(stock)),
        ("get_top10_float_shareholders", lambda: ds.get_top10_float_shareholders(stock)),
        ("get_institution_holdings", lambda: ds.get_institution_holdings(stock)),
        ("get_shareholder_changes", lambda: ds.get_shareholder_changes(stock)),
    ]
    
    for name, fn in interfaces:
        status, detail = test_interface(ds, name, fn)
        results[name] = f"{status} - {detail}"
        print(f"{name}: {status} - {detail}")
    
    print("=" * 80)
    print(f"\nTotal: {len(results)} interfaces tested")
    
    success = sum(1 for v in results.values() if v.startswith("✅"))
    warning = sum(1 for v in results.values() if v.startswith("⚠️"))
    error = sum(1 for v in results.values() if v.startswith("❌"))
    
    print(f"✅ Success: {success}")
    print(f"⚠️ Empty/Timeout: {warning}")
    print(f"❌ Failed: {error}")
    
    return results


if __name__ == "__main__":
    main()