#!/usr/bin/env python3
"""全面数据源接口测试 - 生成CSV二维表

Note: This is a standalone script that requires network access.
Run directly: python tests/test_all_sources_v2.py

For pytest, this test is skipped due to network requirements.
"""

import pytest
pytestmark = pytest.mark.skip(reason="Standalone script requiring network access")

import time
import csv
import sys

import pandas as pd

from analysis_v2.data import (
    AKShareDataSource,
    EastMoneyDataSource,
    BaoStockDataSource,
    TushareDataSource,
    EFinanceDataSource,
)
from analysis_v2.data.lixinger_adapter import LixingerDataSource

ADAPTERS = {
    "AKShare": AKShareDataSource(),
    "EastMoney": EastMoneyDataSource(),
    "BaoStock": BaoStockDataSource(),
    "Tushare": TushareDataSource(),
    "EFinance": EFinanceDataSource(),
    "Lixinger": LixingerDataSource(),
}

TEST_SYMBOL = "000001.XSHE"
TEST_INDEX = "000001.XSHG"

def get_test_args(method_name):
    """根据方法名返回测试参数"""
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
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'valuation_batch' in method_name:
        return {'symbols': [TEST_SYMBOL], 'count': 10}
    elif 'index_valuation' in method_name:
        return {'index_symbol': TEST_INDEX, 'count': 10}
    elif 'financial' in method_name:
        return {'symbol': TEST_SYMBOL, 'table': 'income'}
    elif 'finance_indicators' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'dividend' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'index_components' in method_name:
        return {'index_symbol': TEST_INDEX, 'date': '2024-01-02'}
    elif 'industry_daily' in method_name:
        return {'industry_name': '银行', 'count': 10}
    elif 'industry_list' in method_name:
        return {'level': 'sw_l1'}
    elif 'industry_classification' in method_name:
        return {'symbols': [TEST_SYMBOL]}
    elif 'bond_yield' in method_name:
        return {'count': 10}
    elif 'market_spot' in method_name:
        return {'date': '2024-01-02'}
    elif 'money_flow' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'north_money' in method_name and 'holdings' not in method_name:
        return {'count': 10}
    elif 'north_money_holdings' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'analyst_forecast' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'shareholder_data' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'macro_indicator' in method_name:
        return {'indicator_type': 'gdp', 'count': 10}
    elif 'trading_calendar' in method_name:
        return {'count': 10}
    elif 'stock_info' in method_name:
        return {'symbol': TEST_SYMBOL}
    elif 'ah_premium' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'margin_trading' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'limit_list' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'dragon_tiger_list' in method_name:
        return {'date': '2024-01-02'}
    elif 'dragon_tiger_summary' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'limit_up_pool' in method_name:
        return {'date': '2024-01-02'}
    elif 'limit_down_pool' in method_name:
        return {'date': '2024-01-15'}  # 避免30天限制
    elif 'limit_stats' in method_name:
        return {'count': 10}
    elif 'block_deal' in method_name and 'summary' not in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'block_deal_summary' in method_name:
        return {'date': '2024-01-02'}
    elif 'equity_pledge' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'restricted_release' in method_name:
        return {'count': 10}
    elif 'goodwill_data' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'repurchase_data' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'performance_forecast' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'performance_express' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'institutional_research' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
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
        return {'symbol': '159919.XSHE', 'count': 10}
    elif 'fund_nav' in method_name:
        return {'symbol': '000001.OF', 'count': 10}
    elif 'convert_bond_list' in method_name:
        return {}
    elif 'convert_bond_hist' in method_name:
        return {'symbol': '113009.XSHG', 'count': 10}
    elif 'fund_portfolio' in method_name:
        return {'fund_code': '000001.OF'}
    elif 'lof_list' in method_name:
        return {}
    elif 'cpi_data' in method_name:
        return {'count': 10}
    elif 'ppi_data' in method_name:
        return {'count': 10}
    elif 'pmi_index' in method_name:
        return {'count': 10}
    elif 'm2_supply' in method_name:
        return {'count': 10}
    elif 'gdp' in method_name:
        return {'count': 10}
    elif 'gold_price' in method_name:
        return {'count': 10}
    elif 'crude_oil' in method_name:
        return {'count': 10}
    elif 'shibor_rate' in method_name:
        return {'count': 10}
    elif 'social_financing' in method_name:
        return {'count': 10}
    elif 'foreign_trade' in method_name:
        return {'count': 10}
    elif 'currency_exchange_rate' in method_name:
        return {'count': 10}
    elif 'macro_series' in method_name:
        return {'indicators': ['gdp'], 'count': 10}
    elif 'top_shareholders' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'top10_float_shareholders' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'institution_holdings' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    elif 'shareholder_changes' in method_name:
        return {'symbol': TEST_SYMBOL, 'count': 10}
    else:
        return {'symbol': TEST_SYMBOL, 'count': 10}


def call_method(adapter, method_name: str) -> tuple:
    """调用接口

    Returns:
        (status, elapsed, rows, cols, error)
        status: "OK" | "EMPTY" | "ERR" | "NI" | "SLOW"
    """
    if not hasattr(adapter, method_name):
        return "NI", 0, 0, 0, "方法不存在"

    method = getattr(adapter, method_name)
    args = get_test_args(method_name)

    start = time.time()
    try:
        result = method(**args)
        elapsed = time.time() - start

        if elapsed > 10:
            return "SLOW", elapsed, 0, 0, None

        if isinstance(result, pd.DataFrame):
            rows, cols = len(result), len(result.columns)
            if rows == 0:
                return "EMPTY", elapsed, 0, cols, None
            return "OK", elapsed, rows, cols, None
        elif isinstance(result, (list, dict)):
            rows = len(result) if isinstance(result, list) else sum(len(v) for v in result.values()) if result else 0
            if rows == 0:
                return "EMPTY", elapsed, 0, 0, None
            return "OK", elapsed, rows, 0, None
        elif isinstance(result, pd.DatetimeIndex):
            if len(result) == 0:
                return "EMPTY", elapsed, 0, 0, None
            return "OK", elapsed, len(result), 0, None
        elif result is not None and hasattr(result, '__len__'):
            if len(result) == 0:
                return "EMPTY", elapsed, 0, 0, None
            return "OK", elapsed, len(result), 0, None
        else:
            return "OK", elapsed, 0, 0, None
    except NotImplementedError as e:
        elapsed = time.time() - start
        return "NI", elapsed, 0, 0, str(e)[:80]
    except Exception as e:
        elapsed = time.time() - start
        return "ERR", elapsed, 0, 0, str(e)[:80]


def main():
    from analysis_v2.data.abstract_data_source import AbstractDataSource
    methods = sorted([m for m in dir(AbstractDataSource) if m.startswith('get_') and not m.startswith('__')])

    results = []
    for method in methods:
        row = {'interface': method}
        for name, adapter in ADAPTERS.items():
            status, elapsed, rows, cols, error = call_method(adapter, method)
            if status == "OK":
                row[name] = f"OK({rows}r,{cols}c)"
            elif status == "EMPTY":
                row[name] = f"EMPTY"
            elif status == "NI":
                row[name] = f"NI"
            elif status == "SLOW":
                row[name] = f"SLOW"
            else:
                row[name] = f"ERR"
        results.append(row)

    # Print CSV
    print("interface,AKShare,EastMoney,BaoStock,Tushare,EFinance,Lixinger")
    for r in results:
        print(f"{r['interface']},{r['AKShare']},{r['EastMoney']},{r['BaoStock']},{r['Tushare']},{r['EFinance']},{r['Lixinger']}")

    # Summary
    print("\n# Summary")
    for name in ADAPTERS.keys():
        ok = sum(1 for r in results if r[name].startswith('OK'))
        empty = sum(1 for r in results if r[name] == 'EMPTY')
        ni = sum(1 for r in results if r[name] == 'NI')
        err = sum(1 for r in results if r[name] == 'ERR')
        slow = sum(1 for r in results if 'SLOW' in r[name])
        print(f"# {name}: OK={ok}, EMPTY={empty}, NI={ni}, ERR={err}, SLOW={slow}, Total={ok+empty+ni+err+slow}")

    # Detailed error report
    print("\n# Error Details")
    for r in results:
        errs = []
        for name in ADAPTERS.keys():
            if r[name] in ('ERR', 'NI'):
                errs.append(f"{name}={r[name]}")
        if errs:
            print(f"  {r['interface']}: {', '.join(errs)}")

if __name__ == "__main__":
    main()