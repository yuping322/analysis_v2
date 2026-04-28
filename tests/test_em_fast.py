#!/usr/bin/env python3
"""Test all EastMoneyDataSource interfaces - fast version."""

import warnings
warnings.filterwarnings('ignore')
import time
import sys

from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource
import pandas as pd

def test_interface(name, call_fn):
    try:
        result = call_fn()
        if isinstance(result, pd.DataFrame):
            status = "⚠️ Empty" if result.empty else "✅"
            detail = f"({len(result)}, {len(result.columns)})"
        elif isinstance(result, list):
            status = "⚠️ Empty" if len(result) == 0 else "✅"
            detail = f"({len(result)} items)"
        elif isinstance(result, dict):
            status = "⚠️ Empty" if len(result) == 0 else "✅"
            first_key = next(iter(result), None)
            if first_key and isinstance(result[first_key], pd.DataFrame):
                detail = f"(dict {len(result)} keys, first has {len(result[first_key])} rows)"
            else:
                detail = f"(dict {len(result)} keys)"
        elif isinstance(result, pd.DatetimeIndex):
            status = "⚠️ Empty" if len(result) == 0 else "✅"
            detail = f"({len(result)} dates)"
        elif result is None:
            status = "⚠️ Empty"
            detail = "None"
        else:
            status = "✅"
            detail = str(type(result).__name__)
        return status, detail
    except NotImplementedError as e:
        return "❌", str(e)[:60]
    except Exception as e:
        return "❌", f"({type(e).__name__}: {str(e)[:60]})"

def run():
    ds = EastMoneyDataSource()
    cal = ds.get_trading_calendar()
    recent = cal[-1].strftime('%Y-%m-%d') if len(cal) > 0 else '2026-12-31'
    dragon = cal[-5].strftime('%Y-%m-%d') if len(cal) > 5 else recent
    m_start = cal[-20].strftime('%Y-%m-%d') if len(cal) > 20 else '2026-12-01'
    m_end = cal[-1].strftime('%Y-%m-%d')

    results = []
    tests = [
        # Section 1: 行情数据
        ("get_stock_daily", lambda: ds.get_stock_daily("000001.XSHE", count=5)),
        ("get_stock_daily_batch", lambda: ds.get_stock_daily_batch(["000001.XSHE", "000002.XSHE"], count=5)),
        ("get_stock_minute", lambda: ds.get_stock_minute("000001.XSHE", recent, "5min")),
        ("get_call_auction", lambda: ds.get_call_auction("000001.XSHE", recent)),

        # Section 2: 估值数据
        ("get_valuation", lambda: ds.get_valuation("000001.XSHE")),
        ("get_valuation_batch", lambda: ds.get_valuation_batch(["000001.XSHE", "000002.XSHE"])),
        ("get_index_valuation", lambda: ds.get_index_valuation("000300.XSHG")),

        # Section 3: 财务数据
        ("get_financial (income)", lambda: ds.get_financial("000001.XSHE", "income")),
        ("get_financial (balance)", lambda: ds.get_financial("000001.XSHE", "balance")),
        ("get_finance_indicators", lambda: ds.get_finance_indicators("000001.XSHE")),
        ("get_dividend", lambda: ds.get_dividend("000001.XSHE")),

        # Section 4: 指数与行业
        ("get_index_daily", lambda: ds.get_index_daily("000300.XSHG", count=5)),
        ("get_index_components", lambda: ds.get_index_components("000300.XSHG", recent)),
        ("get_industry_daily", lambda: ds.get_industry_daily("银行", start_date="2025-01-01", end_date="2025-01-31")),
        ("get_industry_list", lambda: ds.get_industry_list("sw_l1")),
        ("get_industry_classification", lambda: ds.get_industry_classification(["000001.XSHE", "000002.XSHE"])),

        # Section 5: 宏观与情绪
        ("get_bond_yield", lambda: ds.get_bond_yield()),
        ("get_market_spot", lambda: ds.get_market_spot(recent)),
        ("get_money_flow", lambda: ds.get_money_flow("000001.XSHE")),
        ("get_north_money", lambda: ds.get_north_money()),
        ("get_north_money_holdings", lambda: ds.get_north_money_holdings("000001.XSHE")),
        ("get_analyst_forecast", lambda: ds.get_analyst_forecast("000001.XSHE")),
        ("get_shareholder_data", lambda: ds.get_shareholder_data("000001.XSHE")),
        ("get_macro_indicator (shibor)", lambda: ds.get_macro_indicator("shibor")),

        # Section 6: 辅助数据
        ("get_trading_calendar", lambda: ds.get_trading_calendar()),
        ("get_stock_info", lambda: ds.get_stock_info("000001.XSHE")),
        ("get_ah_premium", lambda: ds.get_ah_premium("000001.XSHE")),
        ("get_margin_trading", lambda: ds.get_margin_trading("000001.XSHE", start_date=m_start, end_date=m_end)),

        # Section 7: 交易事件
        ("get_dragon_tiger_list", lambda: ds.get_dragon_tiger_list(dragon)),
        ("get_dragon_tiger_summary", lambda: ds.get_dragon_tiger_summary("000001.XSHE")),
        ("get_limit_up_pool", lambda: ds.get_limit_up_pool(recent)),
        ("get_limit_down_pool", lambda: ds.get_limit_down_pool(recent)),
        ("get_limit_stats", lambda: ds.get_limit_stats()),
        ("get_limit_list", lambda: ds.get_limit_list("000001.XSHE")),
        ("get_block_deal", lambda: ds.get_block_deal("000001.XSHE", start_date=m_start, end_date=m_end)),
        ("get_block_deal_summary", lambda: ds.get_block_deal_summary(recent)),

        # Section 8: 公司事件
        ("get_equity_pledge", lambda: ds.get_equity_pledge("000001.XSHE")),
        ("get_restricted_release", lambda: ds.get_restricted_release(start_date=m_start, end_date=m_end)),
        ("get_goodwill_data", lambda: ds.get_goodwill_data("000001.XSHE")),
        ("get_repurchase_data", lambda: ds.get_repurchase_data("000001.XSHE")),
        ("get_performance_forecast", lambda: ds.get_performance_forecast("000001.XSHE")),
        ("get_performance_express", lambda: ds.get_performance_express("000001.XSHE")),
        ("get_institutional_research", lambda: ds.get_institutional_research("000001.XSHE", start_date=m_start)),

        # Section 9: 板块与概念
        ("get_concept_list", lambda: ds.get_concept_list()),
        ("get_concept_constituents", lambda: ds.get_concept_constituents("K030")),
        ("get_stock_industry", lambda: ds.get_stock_industry("000001.XSHE")),
        ("get_name_history", lambda: ds.get_name_history("000001.XSHE")),
        ("get_st_stocks", lambda: ds.get_st_stocks()),

        # Section 10: 基金与可转债
        ("get_etf_list", lambda: ds.get_etf_list()),
        ("get_etf_hist", lambda: ds.get_etf_hist("510300.XSHG", start_date="2025-01-01", end_date="2025-01-31")),
        ("get_fund_nav", lambda: ds.get_fund_nav("000001.XSHG")),
        ("get_convert_bond_list", lambda: ds.get_convert_bond_list()),
        ("get_convert_bond_hist", lambda: ds.get_convert_bond_hist("113009.XSHE")),
        ("get_fund_portfolio", lambda: ds.get_fund_portfolio("000001")),
        ("get_lof_list", lambda: ds.get_lof_list()),

        # Section 11: 宏观扩展
        ("get_cpi_data", lambda: ds.get_cpi_data()),
        ("get_ppi_data", lambda: ds.get_ppi_data()),
        ("get_pmi_index", lambda: ds.get_pmi_index()),
        ("get_gdp", lambda: ds.get_gdp()),
        ("get_m2_supply", lambda: ds.get_m2_supply()),
        ("get_gold_price", lambda: ds.get_gold_price()),
        ("get_crude_oil", lambda: ds.get_crude_oil()),
        ("get_shibor_rate", lambda: ds.get_shibor_rate()),
        ("get_social_financing", lambda: ds.get_social_financing()),
        ("get_foreign_trade", lambda: ds.get_foreign_trade()),
        ("get_currency_exchange_rate", lambda: ds.get_currency_exchange_rate()),
        ("get_macro_series", lambda: ds.get_macro_series(["cpi", "ppi"])),

        # Section 12: 股东深度
        ("get_top_shareholders", lambda: ds.get_top_shareholders("000001.XSHE")),
        ("get_top10_float_shareholders", lambda: ds.get_top10_float_shareholders("000001.XSHE")),
        ("get_institution_holdings", lambda: ds.get_institution_holdings("000001.XSHE")),
        ("get_shareholder_changes", lambda: ds.get_shareholder_changes("000001.XSHE")),
    ]

    print(f"Test params: recent={recent}, dragon={dragon}, m_start={m_start}, m_end={m_end}")
    print()

    for name, fn in tests:
        status, detail = test_interface(name, fn)
        print(f"{name}: {status} {detail}")
        results.append((name, status, detail))
        time.sleep(0.2)

    print()
    print("=" * 70)
    success = sum(1 for _, s, _ in results if s == "✅")
    empty = sum(1 for _, s, _ in results if s == "⚠️ Empty")
    failed = sum(1 for _, s, _ in results if s == "❌")
    print(f"Total: {len(results)} | ✅ {success} | ⚠️ {empty} | ❌ {failed}")

    # Show failed and empty
    print()
    print("⚠️ EMPTY / ❌ FAILED:")
    for n, s, d in results:
        if s != "✅":
            print(f"  {n}: {s} {d}")

if __name__ == "__main__":
    run()