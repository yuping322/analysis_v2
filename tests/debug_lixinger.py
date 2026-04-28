#!/usr/bin/env python3
"""Debug Lixinger adapter - detailed interface analysis"""

import os
for k in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'NO_PROXY', 'no_proxy', 'ALL_PROXY', 'all_proxy']:
    os.environ.pop(k, None)

import time
import pandas as pd
from analysis_v2.data.lixinger_adapter import LixingerDataSource, LixingerClient

client = LixingerClient()
print(f"Token configured: {client.is_available}")
if not client.is_available:
    print("ERROR: LIXINGER_TOKEN not configured")
    exit(1)

ds = LixingerDataSource()

def test_interface(name, func, *args, **kwargs):
    """Test an interface and return results"""
    start = time.time()
    try:
        result = func(*args, **kwargs)
        elapsed = (time.time() - start) * 1000
        return {
            "name": name,
            "success": True,
            "elapsed_ms": round(elapsed, 1),
            "result": result,
            "columns": list(result.columns) if not result.empty else [],
            "shape": result.shape,
            "error": None
        }
    except Exception as e:
        elapsed = (time.time() - start) * 1000
        return {
            "name": name,
            "success": False,
            "elapsed_ms": round(elapsed, 1),
            "result": pd.DataFrame(),
            "columns": [],
            "shape": (0, 0),
            "error": str(e)
        }

print("=" * 80)
print("1. get_valuation (000001)")
print("=" * 80)
r = test_interface("get_valuation", ds.get_valuation, "000001")
print(f"Success: {r['success']}, Time: {r['elapsed_ms']}ms")
print(f"Shape: {r['shape']}")
print(f"Columns: {r['columns']}")
print(r['result'].head(3).to_string() if not r['result'].empty else "EMPTY")

print("\n" + "=" * 80)
print("2. get_financial income (000001)")
print("=" * 80)
r = test_interface("get_financial(income)", ds.get_financial, "000001", "income")
print(f"Success: {r['success']}, Time: {r['elapsed_ms']}ms")
print(f"Shape: {r['shape']}")
print(f"Columns: {r['columns']}")
print(r['result'].head(3).to_string() if not r['result'].empty else "EMPTY")

print("\n" + "=" * 80)
print("3. get_dividend (000001)")
print("=" * 80)
r = test_interface("get_dividend", ds.get_dividend, "000001")
print(f"Success: {r['success']}, Time: {r['elapsed_ms']}ms")
print(f"Shape: {r['shape']}")
print(f"Columns: {r['columns']}")
print(r['result'].head(3).to_string() if not r['result'].empty else "EMPTY")

print("\n" + "=" * 80)
print("4. get_north_money_holdings (000001)")
print("=" * 80)
r = test_interface("get_north_money_holdings", ds.get_north_money_holdings, "000001")
print(f"Success: {r['success']}, Time: {r['elapsed_ms']}ms")
print(f"Shape: {r['shape']}")
print(f"Columns: {r['columns']}")
print(r['result'].head(3).to_string() if not r['result'].empty else "EMPTY")

print("\n" + "=" * 80)
print("5. get_macro_indicator gdp")
print("=" * 80)
r = test_interface("get_macro_indicator(gdp)", ds.get_macro_indicator, "gdp")
print(f"Success: {r['success']}, Time: {r['elapsed_ms']}ms")
print(f"Shape: {r['shape']}")
print(f"Columns: {r['columns']}")
print(f"Error: {r['error']}")
print(r['result'].head(3).to_string() if not r['result'].empty else "EMPTY")

print("\n" + "=" * 80)
print("6. get_macro_indicator shibor")
print("=" * 80)
r = test_interface("get_macro_indicator(shibor)", ds.get_macro_indicator, "shibor")
print(f"Success: {r['success']}, Time: {r['elapsed_ms']}ms")
print(f"Shape: {r['shape']}")
print(f"Columns: {r['columns']}")
print(f"Error: {r['error']}")
print(r['result'].head(3).to_string() if not r['result'].empty else "EMPTY")

print("\n" + "=" * 80)
print("7. get_macro_indicator cpi (should work)")
print("=" * 80)
r = test_interface("get_macro_indicator(cpi)", ds.get_macro_indicator, "cpi")
print(f"Success: {r['success']}, Time: {r['elapsed_ms']}ms")
print(f"Shape: {r['shape']}")
print(f"Columns: {r['columns']}")
print(r['result'].head(3).to_string() if not r['result'].empty else "EMPTY")

print("\n" + "=" * 80)
print("8. get_macro_indicator money_supply (should work)")
print("=" * 80)
r = test_interface("get_macro_indicator(money_supply)", ds.get_macro_indicator, "money_supply")
print(f"Success: {r['success']}, Time: {r['elapsed_ms']}ms")
print(f"Shape: {r['shape']}")
print(f"Columns: {r['columns']}")
print(r['result'].head(3).to_string() if not r['result'].empty else "EMPTY")

print("\n" + "=" * 80)
print("9. Direct API test: macro/gdp")
print("=" * 80)
start = time.time()
resp = client.query_api("macro/gdp", {
    "areaCode": "cn",
    "metricsList": ["gdp", "gdp_c", "gdp_i", "gdp_g", "gdp_ex"],
    "startDate": "2020-01-01",
    "endDate": "2025-12-31"
})
elapsed = (time.time() - start) * 1000
print(f"Response code: {resp.get('code')}")
print(f"Data length: {len(resp.get('data', []))}")
print(f"Time: {elapsed:.1f}ms")
if resp.get('data'):
    print(f"Sample data keys: {resp['data'][0].keys() if resp['data'] else 'N/A'}")

print("\n" + "=" * 80)
print("10. Direct API test: macro/gdp with q.gdp.t (from get_gdp method)")
print("=" * 80)
start = time.time()
resp = client.query_api("macro/gdp", {
    "areaCode": "cn",
    "metricsList": ["q.gdp.t"],
    "startDate": "2020-01-01",
    "endDate": "2025-12-31"
})
elapsed = (time.time() - start) * 1000
print(f"Response code: {resp.get('code')}")
print(f"Data length: {len(resp.get('data', []))}")
print(f"Time: {elapsed:.1f}ms")
if resp.get('data'):
    print(f"Sample data keys: {resp['data'][0].keys() if resp['data'] else 'N/A'}")

print("\n" + "=" * 80)
print("11. Direct API test: macro/interest-rates with shibor metrics")
print("=" * 80)
start = time.time()
resp = client.query_api("macro/interest-rates", {
    "areaCode": "cn",
    "metricsList": ["shibor_on", "shibor_1w", "shibor_2w", "shibor_1m", "shibor_3m", "shibor_6m", "shibor_9m", "shibor_1y"],
    "startDate": "2025-01-01",
    "endDate": "2025-12-31"
})
elapsed = (time.time() - start) * 1000
print(f"Response code: {resp.get('code')}")
print(f"Data length: {len(resp.get('data', []))}")
print(f"Time: {elapsed:.1f}ms")
if resp.get('data'):
    print(f"Sample data keys: {list(resp['data'][0].keys()) if resp['data'] else 'N/A'}")
    print(f"Sample row: {resp['data'][0] if resp['data'] else 'N/A'}")

print("\n" + "=" * 80)
print("12. get_shibor_rate (dedicated method)")
print("=" * 80)
r = test_interface("get_shibor_rate", ds.get_shibor_rate, "2025-01-01", "2025-12-31")
print(f"Success: {r['success']}, Time: {r['elapsed_ms']}ms")
print(f"Shape: {r['shape']}")
print(f"Columns: {r['columns']}")
print(f"Error: {r['error']}")
print(r['result'].head(3).to_string() if not r['result'].empty else "EMPTY")

print("\n" + "=" * 80)
print("13. get_north_money (different from get_north_money_holdings)")
print("=" * 80)
r = test_interface("get_north_money", ds.get_north_money)
print(f"Success: {r['success']}, Time: {r['elapsed_ms']}ms")
print(f"Shape: {r['shape']}")
print(f"Columns: {r['columns']}")
print(r['result'].head(3).to_string() if not r['result'].empty else "EMPTY")