"""
AKShare 数据源测试

使用 USE_REAL_API=true 环境变量启用真实 API 调用。
默认使用 MockDataSource 以避免不必要的真实 API 请求。
"""
import os
import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

USE_REAL_API = os.environ.get("USE_REAL_API", "").lower() in ("true", "1", "yes")

if USE_REAL_API:
    from analysis_v2.data.akshare_adapter import AKShareDataSource
    ds = AKShareDataSource()
else:
    from analysis_v2.data.mock_adapter import MockDataSource
    ds = MockDataSource()

results = []

tests = [
    ('get_stock_daily', lambda: ds.get_stock_daily('000001', count=3)),
    ('get_stock_daily', lambda: ds.get_stock_daily(['000001', '000002'], count=3)),
    ('get_stock_minute', lambda: ds.get_stock_minute('000001', '2024-01-15', '5min')),
    ('get_call_auction', lambda: ds.get_call_auction('000001', '2024-01-15')),
    ('get_valuation', lambda: ds.get_valuation('000001')),
    ('get_valuation', lambda: ds.get_valuation(['000001', '000002'])),
    ('get_index_valuation', lambda: ds.get_index_valuation('000300')),
    ('get_financial', lambda: ds.get_financial('000001', 'income')),
    ('get_finance_indicators', lambda: ds.get_finance_indicators('000001')),
    ('get_dividend', lambda: ds.get_dividend('000001')),
    ('get_index_daily', lambda: ds.get_index_daily('000300', count=3)),
    ('get_index_components', lambda: ds.get_index_components('000300', '2024-01-15')),
    ('get_industry_daily', lambda: ds.get_industry_daily('银行', count=3)),
    ('get_industry_list', lambda: ds.get_industry_list('sw_l1')),
    ('get_industry_classification', lambda: ds.get_industry_classification(['000001', '000002'])),
    ('get_bond_yield', lambda: ds.get_bond_yield(count=10)),
    ('get_market_spot', lambda: ds.get_market_spot('2024-01-15')),
    ('get_money_flow', lambda: ds.get_money_flow('000001', count=5)),
    ('get_north_money', lambda: ds.get_north_money(count=5)),
    ('get_north_money_holdings', lambda: ds.get_north_money_holdings('000001')),
    ('get_analyst_forecast', lambda: ds.get_analyst_forecast('000001')),
    ('get_shareholder_data', lambda: ds.get_shareholder_data('000001')),
    ('get_macro_indicator', lambda: ds.get_macro_indicator('shibor', count=5)),
    ('get_trading_calendar', lambda: ds.get_trading_calendar(count=10)),
    ('get_stock_info', lambda: ds.get_stock_info('000001')),
    ('get_ah_premium', lambda: ds.get_ah_premium('000001')),
    ('get_margin_trading', lambda: ds.get_margin_trading('000001')),
    ('get_dragon_tiger_list', lambda: ds.get_dragon_tiger_list('2024-01-15')),
    ('get_dragon_tiger_summary', lambda: ds.get_dragon_tiger_summary('000001')),
    ('get_limit_up_pool', lambda: ds.get_limit_up_pool('2024-01-15')),
    ('get_limit_down_pool', lambda: ds.get_limit_down_pool('2024-01-15')),
    ('get_limit_stats', lambda: ds.get_limit_stats()),
    ('get_limit_list', lambda: ds.get_limit_list('000001')),
    ('get_block_deal', lambda: ds.get_block_deal('000001')),
    ('get_block_deal_summary', lambda: ds.get_block_deal_summary('2024-01-15')),
    ('get_equity_pledge', lambda: ds.get_equity_pledge('000001')),
    ('get_restricted_release', lambda: ds.get_restricted_release()),
    ('get_goodwill_data', lambda: ds.get_goodwill_data('000001')),
    ('get_repurchase_data', lambda: ds.get_repurchase_data('000001')),
    ('get_performance_forecast', lambda: ds.get_performance_forecast('000001')),
    ('get_performance_express', lambda: ds.get_performance_express('000001')),
    ('get_institutional_research', lambda: ds.get_institutional_research('000001')),
    ('get_concept_list', lambda: ds.get_concept_list()),
    ('get_concept_constituents', lambda: ds.get_concept_constituents('BK0001')),
    ('get_stock_industry', lambda: ds.get_stock_industry('000001')),
    ('get_name_history', lambda: ds.get_name_history('000001')),
    ('get_st_stocks', lambda: ds.get_st_stocks()),
    ('get_etf_list', lambda: ds.get_etf_list()),
    ('get_etf_hist', lambda: ds.get_etf_hist('159920')),
    ('get_fund_nav', lambda: ds.get_fund_nav('000001')),
    ('get_convert_bond_list', lambda: ds.get_convert_bond_list()),
    ('get_convert_bond_hist', lambda: ds.get_convert_bond_hist('113009')),
    ('get_fund_portfolio', lambda: ds.get_fund_portfolio('000001')),
    ('get_lof_list', lambda: ds.get_lof_list()),
    ('get_cpi_data', lambda: ds.get_cpi_data()),
    ('get_ppi_data', lambda: ds.get_ppi_data()),
    ('get_pmi_index', lambda: ds.get_pmi_index()),
    ('get_m2_supply', lambda: ds.get_m2_supply()),
    ('get_gdp', lambda: ds.get_gdp()),
    ('get_gold_price', lambda: ds.get_gold_price()),
    ('get_crude_oil', lambda: ds.get_crude_oil()),
    ('get_shibor_rate', lambda: ds.get_shibor_rate()),
    ('get_social_financing', lambda: ds.get_social_financing()),
    ('get_foreign_trade', lambda: ds.get_foreign_trade()),
    ('get_currency_exchange_rate', lambda: ds.get_currency_exchange_rate()),
    ('get_macro_series', lambda: ds.get_macro_series(['cpi', 'ppi'])),
    ('get_top_shareholders', lambda: ds.get_top_shareholders('000001')),
    ('get_top10_float_shareholders', lambda: ds.get_top10_float_shareholders('000001')),
    ('get_institution_holdings', lambda: ds.get_institution_holdings('000001')),
    ('get_shareholder_changes', lambda: ds.get_shareholder_changes('000001')),
]

import warnings
warnings.filterwarnings('ignore')

for name, fn in tests:
    import time
    try:
        t0 = time.time()
        r = fn()
        t = (time.time()-t0)*1000
        if r is None:
            results.append((name, 'NULL', f'{t:.0f}ms'))
        elif hasattr(r, 'empty') and r.empty:
            results.append((name, 'EMPTY', f'{t:.0f}ms'))
        elif hasattr(r, 'shape'):
            results.append((name, 'OK', f'{r.shape}, {t:.0f}ms'))
        elif isinstance(r, dict):
            results.append((name, 'OK', f'dict with {len(r)} keys, {t:.0f}ms'))
        elif isinstance(r, list):
            results.append((name, 'OK', f'{len(r)} items, {t:.0f}ms'))
        else:
            results.append((name, 'OK', f'{type(r).__name__}, {t:.0f}ms'))
    except NotImplementedError:
        results.append((name, 'NOT_IMPL', ''))
    except Exception as e:
        results.append((name, 'ERROR', str(e)[:80]))

print('AKShare:')
for name, status, info in results:
    print(f'{name}: {status} ({info})')