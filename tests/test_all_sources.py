#!/usr/bin/env python3
"""全面数据源接口测试 - 生成二维表

Note: This is a standalone script that requires network access.
Run directly: python tests/test_all_sources.py

For pytest, this test is skipped due to network requirements.
"""

import pytest
pytestmark = pytest.mark.skip(reason="Standalone script requiring network access")

import time
import sys
from typing import Dict, Any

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


def call_method(adapter, method_name: str) -> tuple:
    """调用接口，返回(是否成功, 响应时间, 行数, 列数)"""
    if not hasattr(adapter, method_name):
        return False, 0, 0, 0, f"方法不存在"

    method = getattr(adapter, method_name)
    start = time.time()
    try:
        result = method(symbol=TEST_SYMBOL, count=10) if 'stock' in method_name and 'daily' in method_name else \
                method(symbol=TEST_INDEX, count=10) if 'index' in method_name else \
                method(count=10) if 'calendar' in method_name else \
                method(date="2024-01-02") if 'auction' in method_name or 'dragon' in method_name or 'limit' in method_name or 'block' in method_name else \
                method(indicator_type="gdp") if 'macro_indicator' in method_name else \
                method(industry_name="银行") if 'industry_daily' in method_name else \
                method(industry_name="sw_l1") if 'industry_list' in method_name else \
                method(industry_name="银行") if 'industry_daily' in method_name else \
                method() if method_name in ['get_etf_list', 'get_concept_list', 'get_st_stocks', 'get_lof_list', 'get_convert_bond_list'] else \
                method(symbol=TEST_SYMBOL) if method_name in ['get_stock_info', 'get_stock_industry', 'get_name_history'] else \
                method(symbol=TEST_SYMBOL, table="income") if 'financial' in method_name else \
                method(symbol=TEST_SYMBOL, start_date="2024-01-01", end_date="2024-01-31") if 'money_flow' in method_name or 'north_money' in method_name else \
                method(start_date="2024-01-01", end_date="2024-01-31") if 'bond' in method_name or 'cpi' in method_name or 'ppi' in method_name or 'pmi' in method_name or 'm2' in method_name or 'gdp' in method_name or 'gold' in method_name or 'crude' in method_name or 'shibor' in method_name or 'social' in method_name or 'foreign_trade' in method_name else \
                method(symbol=TEST_SYMBOL, count=10)
        elapsed = time.time() - start

        if isinstance(result, pd.DataFrame):
            return True, elapsed, len(result), len(result.columns), None
        elif isinstance(result, (list, dict)):
            return True, elapsed, len(result) if isinstance(result, list) else sum(len(v) for v in result.values()) if result else 0, 0, None
        elif result is not None and hasattr(result, '__len__'):
            return True, elapsed, len(result), 0, None
        else:
            return True, elapsed, 0, 0, None
    except Exception as e:
        elapsed = time.time() - start
        return False, elapsed, 0, 0, str(e)[:50]


def main():
    # 获取所有get_方法
    from analysis_v2.data.abstract_data_source import AbstractDataSource
    methods = sorted([m for m in dir(AbstractDataSource) if m.startswith('get_') and not m.startswith('__')])

    print(f"{'接口名称':<30} | {'AKShare':>12} | {'EastMoney':>12} | {'BaoStock':>12} | {'Tushare':>12} | {'EFinance':>12} | {'Lixinger':>12}")
    print("-" * 120)

    results = {}
    for method in methods:
        row_results = {}
        for name, adapter in ADAPTERS.items():
            ok, elapsed, rows, cols, error = call_method(adapter, method)
            if not ok:
                row_results[name] = f"ERR({elapsed:.2f}s)"
            elif elapsed > 10:
                row_results[name] = f"慢({elapsed:.1f}s,{rows}r)"
            else:
                row_results[name] = f"OK({elapsed:.2f}s,{rows}r,{cols}c)"

        results[method] = row_results
        print(f"{method:<30} | {row_results.get('AKShare',''):>12} | {row_results.get('EastMoney',''):>12} | {row_results.get('BaoStock',''):>12} | {row_results.get('Tushare',''):>12} | {row_results.get('EFinance',''):>12} | {row_results.get('Lixinger',''):>12}")

    # 统计
    print("\n" + "=" * 120)
    print("统计汇总")
    print("=" * 120)

    for name in ADAPTERS.keys():
        ok_count = sum(1 for m in methods if results[m].get(name, '').startswith('OK'))
        err_count = sum(1 for m in methods if results[m].get(name, '').startswith('ERR'))
        slow_count = sum(1 for m in methods if '慢(' in results[m].get(name, ''))
        print(f"{name}: OK={ok_count}, ERR={err_count}, 慢(>10s)={slow_count}")

if __name__ == "__main__":
    main()