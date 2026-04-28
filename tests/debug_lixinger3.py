#!/usr/bin/env python3
"""Debug Lixinger - detailed investigation of issues"""

import os
for k in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'NO_PROXY', 'no_proxy', 'ALL_PROXY', 'all_proxy']:
    os.environ.pop(k, None)

import time
import pandas as pd
from analysis_v2.data.lixinger_adapter import LixingerDataSource, LixingerClient

client = LixingerClient()
ds = LixingerDataSource()

print("=" * 80)
print("DETAILED ANALYSIS")
print("=" * 80)

print("\n" + "=" * 80)
print("1. get_financial DEBUG - trace exactly what happens")
print("=" * 80)

# Simulate exactly what get_financial does
symbol = "000001"
table = "income"
period = "quarterly"

table_metrics = {
    "income": ds._INCOME_METRICS,
    "balance": ds._BALANCE_METRICS,
    "cashflow": ds._CASHFLOW_METRICS,
}
metrics = table_metrics.get(table)
print(f"Using metrics: {metrics}")

params = {"stockCodes": [symbol], "metricsList": metrics, "date": "latest"}
print(f"Params: {params}")

resp = client.query_api("cn/company/fs/non_financial", params)
print(f"API response code: {resp.get('code')}")
print(f"API response data length: {len(resp.get('data', []))}")

data = resp.get("data", [])
print(f"Raw data item: {data[0] if data else 'N/A'}")

df = pd.json_normalize(data)
print(f"\nAfter json_normalize:")
print(f"  Shape: {df.shape}")
print(f"  Columns: {list(df.columns)}")

df_renamed = df.rename(columns=ds._FINANCIAL_COL_MAP)
print(f"\nAfter rename:")
print(f"  Columns: {list(df_renamed.columns)}")
print(f"  'date' in columns: {'date' in df_renamed.columns}")

if 'date' in df_renamed.columns:
    print(f"\nDataFrame head:")
    print(df_renamed.head())

# Check if symbol column exists after rename
if 'symbol' in df_renamed.columns:
    print(f"\nGrouping by symbol:")
    for sym, group in df_renamed.groupby("symbol"):
        print(f"  Symbol: {sym}, Group shape: {group.shape}")
        processed = ds._process_financial_group(group, period)
        print(f"  After _process_financial_group: {processed.shape}")

print("\n" + "=" * 80)
print("2. SHIBOR investigation - why only shibor_on returned")
print("=" * 80)

print("\nTesting get_bond_yield which works for shibor:")
df = ds.get_bond_yield("2025-01-01", "2025-12-31")
print(f"Columns: {list(df.columns)}")
print(f"Shape: {df.shape}")

print("\nTesting get_macro_indicator shibor:")
df = ds.get_macro_indicator("shibor", "2025-01-01", "2025-12-31")
print(f"Columns: {list(df.columns)}")
print(f"Shape: {df.shape}")

print("\nLooking at the metric mapping in get_macro_indicator:")
macro_configs = {
    "shibor": {
        "api": "macro/interest-rates",
        "metrics": ["shibor_on", "shibor_1w", "shibor_2w", "shibor_1m", "shibor_3m", "shibor_6m", "shibor_9m", "shibor_1y"],
    },
}
print(f"Code uses: {macro_configs['shibor']['metrics']}")

print("\nBut get_bond_yield uses:")
bond_yield_metrics = ["rmb_bdirofi_d", "rmb_bdirofi_y1", "rmb_bdirofi_y3", "rmb_bdirofi_y5", "rmb_bdirofi_y10", "lpr_y1", "lpr_y5", "shibor_on", "shibor_m3", "shibor_y1"]
print(f"get_bond_yield uses: {bond_yield_metrics}")
print("Note: shibor_m3 and shibor_y1 vs shibor_3m and shibor_1y")

print("\nTesting with corrected metric names:")
resp = client.query_api("macro/interest-rates", {
    "areaCode": "cn",
    "metricsList": ["shibor_on", "shibor_m3", "shibor_y1"],
    "startDate": "2025-01-01",
    "endDate": "2025-12-31"
})
print(f"Response code: {resp.get('code')}")
print(f"Data length: {len(resp.get('data', []))}")
if resp.get('data'):
    print(f"First item: {resp['data'][0]}")

print("\n" + "=" * 80)
print("3. CPI vs GDP - why CPI fails but GDP works via macro indicator")
print("=" * 80)

print("\nDirect API test - macro/price-index with m.cpi.t:")
resp = client.query_api("macro/price-index", {
    "areaCode": "cn",
    "metricsList": ["m.cpi.t", "m.cpi_fi.t", "m.cpi_nc.t"],
    "startDate": "2020-01-01",
    "endDate": "2025-12-31"
})
print(f"Response code: {resp.get('code')}")
print(f"Data length: {len(resp.get('data', []))}")
if resp.get('data'):
    print(f"First item: {resp['data'][0]}")

print("\nDirect API test - macro/gdp with q.gdp.t:")
resp = client.query_api("macro/gdp", {
    "areaCode": "cn",
    "metricsList": ["q.gdp.t"],
    "startDate": "2020-01-01",
    "endDate": "2025-12-31"
})
print(f"Response code: {resp.get('code')}")
print(f"Data length: {len(resp.get('data', []))}")
if resp.get('data'):
    print(f"First item: {resp['data'][0]}")

print("\n" + "=" * 80)
print("4. GDP indicator name mismatch - get_macro_indicator vs get_gdp")
print("=" * 80)

print("\nIn get_macro_indicator, GDP config uses:")
gdp_config = {
    "api": "macro/gdp",
    "metrics": ["gdp", "gdp_c", "gdp_i", "gdp_g", "gdp_ex"],
}
print(f"  metrics: {gdp_config['metrics']}")

print("\nBut get_gdp uses:")
print(f"  metrics: ['q.gdp.t']")

print("\nDirect API test - macro/gdp with 'gdp' metrics (what get_macro_indicator uses):")
resp = client.query_api("macro/gdp", {
    "areaCode": "cn",
    "metricsList": ["gdp", "gdp_c", "gdp_i", "gdp_g", "gdp_ex"],
    "startDate": "2020-01-01",
    "endDate": "2025-12-31"
})
print(f"Response code: {resp.get('code')}")
print(f"Data length: {len(resp.get('data', []))}")

print("\nDirect API test - macro/gdp with 'q.gdp.t' (what get_gdp uses):")
resp = client.query_api("macro/gdp", {
    "areaCode": "cn",
    "metricsList": ["q.gdp.t"],
    "startDate": "2020-01-01",
    "endDate": "2025-12-31"
})
print(f"Response code: {resp.get('code')}")
print(f"Data length: {len(resp.get('data', []))}")
if resp.get('data'):
    print(f"First item: {resp['data'][0]}")

print("\n" + "=" * 80)
print("5. Testing get_north_money (not get_north_money_holdings)")
print("=" * 80)

print("\nget_north_money:")
start = time.time()
df = ds.get_north_money("2025-01-01", "2025-12-31")
elapsed = (time.time() - start) * 1000
print(f"Success: {not df.empty}, Time: {elapsed:.1f}ms")
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(df.head(3).to_string() if not df.empty else "EMPTY")

print("\nget_north_money_holdings (NOT same as get_north_money):")
start = time.time()
df = ds.get_north_money_holdings("000001")
elapsed = (time.time() - start) * 1000
print(f"Success: {not df.empty}, Time: {elapsed:.1f}ms")
print(f"Shape: {df.shape}")
print(f"Returns: {df.head(3).to_string() if not df.empty else 'EMPTY (code says not supported)'}")
print("NOTE: get_north_money_holdings is NOT the same as get_north_money!")