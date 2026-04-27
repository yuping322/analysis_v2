#!/usr/bin/env python3
"""Test Tushare and Lixinger data sources"""

import sys
import time
import json

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2")

from data.tushare_adapter import TushareDataSource
from data.lixinger_adapter import LixingerDataSource

def test_interface(ds_name, func, **kwargs):
    """Test a single interface and return result dict"""
    start = time.time()
    try:
        result = func(**kwargs)
        latency_ms = int((time.time() - start) * 1000)
        has_data = not result.empty if hasattr(result, 'empty') else bool(result)
        sample = None
        if has_data:
            df = result if hasattr(result, 'empty') else None
            if df is not None and not df.empty:
                sample = json.loads(df.head(1).to_json(orient="records"))
        return {
            "source": ds_name,
            "status": "OK",
            "latency_ms": latency_ms,
            "has_data": "yes" if has_data else "no",
            "sample": sample,
            "error_msg": None
        }
    except Exception as e:
        latency_ms = int((time.time() - start) * 1000)
        return {
            "source": ds_name,
            "status": "Failed",
            "latency_ms": latency_ms,
            "has_data": "no",
            "sample": None,
            "error_msg": str(e)[:200]
        }

def get_func_name(func):
    return func.__name__

# Test Tushare
print("=" * 60)
print("Testing Tushare DataSource")
print("=" * 60)

ts = TushareDataSource()

tushare_tests = [
    ("get_stock_daily", ts.get_stock_daily, {"symbol": "000001.SZ", "count": 1}),
    ("get_valuation", ts.get_valuation, {"symbol": "000001.SZ"}),
    ("get_financial", ts.get_financial, {"symbol": "000001.SZ", "table": "income", "period": "quarterly"}),
    ("get_north_money", ts.get_north_money, {"count": 1}),
    ("get_index_components", ts.get_index_components, {"index_symbol": "000300.XSHG", "date": "2024-01-02"}),
]

tushare_results = []
for name, func, kwargs in tushare_tests:
    result = test_interface("Tushare", func, **kwargs)
    result["interface_name"] = name
    tushare_results.append(result)
    status_icon = "OK" if result["status"] == "OK" else "FAIL"
    data_icon = "has_data" if result["has_data"] == "yes" else "no_data"
    print(f"[{status_icon}] {name}: {result['latency_ms']}ms, {data_icon}")

# Test Lixinger
print("\n" + "=" * 60)
print("Testing Lixinger DataSource")
print("=" * 60)

lx = LixingerDataSource()

lixinger_tests = [
    ("get_valuation", lx.get_valuation, {"symbol": "000001.SZ"}),
    ("get_financial", lx.get_financial, {"symbol": "000001.SZ", "table": "income", "period": "quarterly"}),
    ("get_dividend", lx.get_dividend, {"symbol": "000001.SZ"}),
    ("get_macro_indicator", lx.get_macro_indicator, {"indicator_type": "gdp", "count": 1}),
    ("get_north_money_holdings", lx.get_north_money_holdings, {"symbol": "000001.SZ", "count": 1}),
]

lixinger_results = []
for name, func, kwargs in lixinger_tests:
    result = test_interface("Lixinger", func, **kwargs)
    result["interface_name"] = name
    lixinger_results.append(result)
    status_icon = "OK" if result["status"] == "OK" else "FAIL"
    data_icon = "has_data" if result["has_data"] == "yes" else "no_data"
    print(f"[{status_icon}] {name}: {result['latency_ms']}ms, {data_icon}")

# Print JSON table
all_results = tushare_results + lixinger_results
print("\n" + "=" * 60)
print("JSON Results:")
print("=" * 60)
for r in all_results:
    print(json.dumps(r, indent=2, ensure_ascii=False))