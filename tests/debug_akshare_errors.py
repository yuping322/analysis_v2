#!/usr/bin/env python3
"""诊断 AKShare 所有 ERR 接口的具体失败原因"""

import sys
import traceback
import pandas as pd
import akshare as ak

from analysis_v2.data.akshare_adapter import AKShareDataSource

TEST_SYMBOL = "000001.XSHE"
TEST_INDEX = "000001.XSHG"

def get_test_args(method_name):
    if 'stock_daily' in method_name and 'batch' not in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'stock_daily_batch' in method_name:
        return {'symbols': [TEST_SYMBOL], 'count': 10}
    elif 'index_daily' in method_name:
        return {'symbol': TEST_INDEX, 'count': 10}
    elif 'stock_minute' in method_name:
        return {'symbol': TEST_SYMBOL, 'date': '2024-01-02', 'freq': '5min'}
    elif 'call_auction' in method_name:
        return {'symbol': TEST_SYMBOL, 'date': '2024-01-02'}
    elif 'valuation' in method_name and 'batch' not in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'valuation_batch' in method_name:
        return {'symbols': [TEST_SYMBOL]}
    elif 'index_valuation' in method_name:
        return {'index_symbol': TEST_INDEX}
    elif 'financial' in method_name:
        return {'symbol': TEST_SYMBOL, 'table': 'income'}
    elif 'finance_indicators' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'dividend' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'index_components' in method_name:
        return {'index_symbol': TEST_INDEX, 'date': '2024-01-02'}
    elif 'industry_daily' in method_name:
        return {'industry_name': '银行'}
    elif 'industry_list' in method_name:
        return {'level': 'sw_l1'}
    elif 'industry_classification' in method_name:
        return {'symbols': [TEST_SYMBOL]}
    elif 'bond_yield' in method_name:
        return {}
    elif 'market_spot' in method_name:
        return {'date': '2024-01-02'}
    elif 'money_flow' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'north_money' in method_name and 'holdings' not in method_name:
        return {}
    elif 'north_money_holdings' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'analyst_forecast' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'shareholder_data' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'macro_indicator' in method_name:
        return {'indicator_type': 'shibor'}
    elif 'trading_calendar' in method_name:
        return {}
    elif 'stock_info' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'ah_premium' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'margin_trading' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'limit_list' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'dragon_tiger_list' in method_name:
        return {'date': '2024-01-02'}
    elif 'dragon_tiger_summary' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'limit_up_pool' in method_name:
        return {'date': '2024-01-02'}
    elif 'limit_down_pool' in method_name:
        return {'date': '2024-01-15'}
    elif 'limit_stats' in method_name:
        return {}
    elif 'block_deal' in method_name and 'summary' not in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'block_deal_summary' in method_name:
        return {'date': '2024-01-02'}
    elif 'equity_pledge' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'restricted_release' in method_name:
        return {}
    elif 'goodwill_data' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'repurchase_data' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'performance_forecast' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'performance_express' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'institutional_research' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'concept_list' in method_name:
        return {}
    elif 'concept_constituents' in method_name:
        return {'concept_code': 'BK0001'}
    elif 'stock_industry' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'name_history' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'st_stocks' in method_name:
        return {}
    elif 'etf_list' in method_name:
        return {}
    elif 'etf_hist' in method_name:
        return {'symbol': '159919.XSHE'}
    elif 'fund_nav' in method_name:
        return {'symbol': '000001.OF'}
    elif 'convert_bond_list' in method_name:
        return {}
    elif 'convert_bond_hist' in method_name:
        return {'symbol': '113009.XSHG'}
    elif 'fund_portfolio' in method_name:
        return {'fund_code': '000001.OF'}
    elif 'lof_list' in method_name:
        return {}
    elif 'cpi_data' in method_name:
        return {}
    elif 'ppi_data' in method_name:
        return {}
    elif 'pmi_index' in method_name:
        return {}
    elif 'm2_supply' in method_name:
        return {}
    elif 'gdp' in method_name:
        return {}
    elif 'gold_price' in method_name:
        return {}
    elif 'crude_oil' in method_name:
        return {}
    elif 'shibor_rate' in method_name:
        return {}
    elif 'social_financing' in method_name:
        return {}
    elif 'foreign_trade' in method_name:
        return {}
    elif 'currency_exchange_rate' in method_name:
        return {}
    elif 'macro_series' in method_name:
        return {'indicators': ['gdp']}
    elif 'top_shareholders' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'top10_float_shareholders' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'institution_holdings' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'shareholder_changes' in method_name:
        return {'symbol': TEST_SYMBOL}
    else:
        return {'symbol': TEST_SYMBOL}


# 根据测试报告，这些接口在 AKShare 中返回 ERR
ERR_METHODS = [
    # 估值数据
    'get_valuation', 'get_valuation_batch', 'get_index_valuation',
    # 财务数据
    'get_finance_indicators',
    # 宏观与资金流
    'get_bond_yield', 'get_money_flow', 'get_north_money', 'get_north_money_holdings',
    'get_analyst_forecast',
    # 辅助数据
    'get_trading_calendar', 'get_ah_premium',
    # 交易事件
    'get_dragon_tiger_summary', 'get_limit_list',
    # 公司事件
    'get_equity_pledge', 'get_restricted_release', 'get_goodwill_data',
    'get_repurchase_data', 'get_performance_forecast', 'get_performance_express',
    'get_institutional_research',
    # 板块与概念
    'get_concept_constituents', 'get_stock_industry',
    # 基金与可转债
    'get_etf_hist', 'get_fund_nav', 'get_convert_bond_hist',
    # 宏观扩展
    'get_cpi_data', 'get_ppi_data', 'get_pmi_index', 'get_m2_supply',
    'get_gdp', 'get_gold_price', 'get_crude_oil', 'get_shibor_rate',
    'get_social_financing', 'get_foreign_trade', 'get_currency_exchange_rate',
    'get_macro_series',
    # 股东深度
    'get_top_shareholders', 'get_top10_float_shareholders',
    'get_institution_holdings', 'get_shareholder_changes',
]


def main():
    adapter = AKShareDataSource()
    
    print("=" * 80)
    print("AKShare ERR 接口诊断报告")
    print("=" * 80)
    
    for method_name in ERR_METHODS:
        if not hasattr(adapter, method_name):
            print(f"\n❌ {method_name}: 方法不存在")
            continue
            
        method = getattr(adapter, method_name)
        args = get_test_args(method_name)
        
        print(f"\n{'='*60}")
        print(f"🔍 {method_name}")
        print(f"   参数: {args}")
        print(f"{'='*60}")
        
        try:
            result = method(**args)
            
            if isinstance(result, pd.DataFrame):
                if result.empty:
                    print(f"   ⚠️  返回空 DataFrame")
                    # 尝试直接调用 akshare 底层 API
                    print(f"   📋 尝试直接调用 akshare 底层 API...")
                    try_direct_akshare(method_name, args)
                else:
                    print(f"   ✅ 成功! 返回 {len(result)} 行, {len(result.columns)} 列")
                    print(f"   列名: {list(result.columns)[:10]}...")
            elif isinstance(result, list):
                if len(result) == 0:
                    print(f"   ⚠️  返回空列表")
                    try_direct_akshare(method_name, args)
                else:
                    print(f"   ✅ 成功! 返回 {len(result)} 项")
            elif isinstance(result, dict):
                print(f"   ✅ 成功! 返回 dict with {len(result)} keys")
            elif isinstance(result, pd.DatetimeIndex):
                if len(result) == 0:
                    print(f"   ⚠️  返回空 DatetimeIndex")
                    try_direct_akshare(method_name, args)
                else:
                    print(f"   ✅ 成功! 返回 {len(result)} 个日期")
            else:
                print(f"   ⚠️  返回未知类型: {type(result)}")
                
        except Exception as e:
            print(f"   ❌ 异常: {type(e).__name__}: {e}")
            # 打印详细堆栈
            print(f"   📋 详细堆栈:")
            tb = traceback.format_exc()
            for line in tb.split('\n')[-10:]:
                if line.strip():
                    print(f"      {line}")


def try_direct_akshare(method_name, args):
    """尝试直接调用 akshare 底层 API"""
    
    # 根据方法名映射到可能的 akshare API
    api_mapping = {
        'get_valuation': lambda: ak.stock_value_em(symbol='000001'),
        'get_index_valuation': lambda: ak.stock_index_pe_lg(symbol='沪深300'),
        'get_trading_calendar': lambda: ak.tool_trade_date_hist_sina(),
        'get_bond_yield': lambda: ak.bond_zh_us_rate(),
        'get_north_money': lambda: ak.stock_hsgt_hist_em(symbol='北向资金'),
        'get_north_money_holdings': lambda: ak.stock_hsgt_individual_em(symbol='000001'),
        'get_money_flow': lambda: ak.stock_individual_fund_flow(stock='000001', market='sz'),
        'get_finance_indicators': lambda: ak.stock_financial_analysis_indicator_em(symbol='000001.SZ', indicator='按报告期'),
        'get_analyst_forecast': lambda: ak.stock_profit_forecast_ths(symbol='000001'),
        'get_ah_premium': lambda: ak.stock_zh_ah_daily(symbol='AH2100001', period='daily'),
        'get_top_shareholders': lambda: ak.stock_gdfx_top_10_em(symbol='000001'),
        'get_etf_hist': lambda: ak.fund_etf_hist_em(symbol='159919', period='daily', start_date='20240101', end_date='20240110'),
        'get_fund_nav': lambda: ak.fund_open_fund_info_em(symbol='000001', indicator='单位净值走势'),
        'get_cpi_data': lambda: ak.macro_china_cpi(),
        'get_gdp': lambda: ak.macro_china_gdp(),
        'get_shibor_rate': lambda: ak.macro_china_shibor_all(),
    }
    
    if method_name in api_mapping:
        try:
            api_fn = api_mapping[method_name]
            result = api_fn()
            if isinstance(result, pd.DataFrame):
                print(f"   🔧 底层 API 成功! 返回 {len(result)} 行, {len(result.columns)} 列")
                print(f"   列名: {list(result.columns)}")
                if len(result) > 0:
                    print(f"   示例数据:\n{result.head(2)}")
            else:
                print(f"   🔧 底层 API 返回: {type(result)}")
        except Exception as e:
            print(f"   🔧 底层 API 也失败: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
