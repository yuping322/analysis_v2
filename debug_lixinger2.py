#!/usr/bin/env python3
"""Debug Lixinger - deeper investigation"""

import os
for k in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'NO_PROXY', 'no_proxy', 'ALL_PROXY', 'all_proxy']:
    os.environ.pop(k, None)

import time
import pandas as pd
from analysis_v2.data.lixinger_adapter import LixingerDataSource, LixingerClient

client = LixingerClient()
ds = LixingerDataSource()

print("=" * 80)
print("A. Investigate get_financial failure")
print("=" * 80)
print("\n1. Direct API call - cn/company/fs/non_financial with income metrics:")
resp = client.query_api("cn/company/fs/non_financial", {
    "stockCodes": ["000001"],
    "metricsList": ["q.ps.toi.t", "q.ps.toc.t", "q.ps.oc.t", "q.ps.op.t"],
    "date": "latest"
})
print(f"Response code: {resp.get('code')}")
print(f"Data length: {len(resp.get('data', []))}")
if resp.get('data'):
    print(f"First item keys: {resp['data'][0].keys()}")
    print(f"Sample: {resp['data'][0]}")

print("\n2. Trying with balance metrics:")
resp = client.query_api("cn/company/fs/non_financial", {
    "stockCodes": ["000001"],
    "metricsList": ["q.bs.ta.t", "q.bs.fa.t"],
    "date": "latest"
})
print(f"Response code: {resp.get('code')}")
print(f"Data length: {len(resp.get('data', []))}")
if resp.get('data'):
    print(f"First item keys: {resp['data'][0].keys()}")
    print(f"Sample: {resp['data'][0]}")

print("\n3. Trying with cashflow metrics:")
resp = client.query_api("cn/company/fs/non_financial", {
    "stockCodes": ["000001"],
    "metricsList": ["q.cf.oncf.t", "q.cf.icf.t"],
    "date": "latest"
})
print(f"Response code: {resp.get('code')}")
print(f"Data length: {len(resp.get('data', []))}")
if resp.get('data'):
    print(f"First item keys: {resp['data'][0].keys()}")
    print(f"Sample: {resp['data'][0]}")

print("\n" + "=" * 80)
print("B. SHIBOR investigation - direct API call with different metrics")
print("=" * 80)
print("\n1. Try shibor with startDate and endDate (like the code does):")
resp = client.query_api("macro/interest-rates", {
    "areaCode": "cn",
    "metricsList": ["shibor_on", "shibor_1w", "shibor_2w", "shibor_1m", "shibor_3m", "shibor_6m", "shibor_9m", "shibor_1y"],
    "startDate": "2025-01-01",
    "endDate": "2025-12-31"
})
print(f"Response code: {resp.get('code')}")
print(f"Data length: {len(resp.get('data', []))}")
if resp.get('data') and len(resp['data']) > 0:
    print(f"First item keys: {resp['data'][0].keys()}")
    print(f"First 3 items:")
    for item in resp['data'][:3]:
        print(f"  {item}")

print("\n2. Try with different SHIBOR metric names (m.shibor.*):")
resp = client.query_api("macro/interest-rates", {
    "areaCode": "cn",
    "metricsList": ["m.shibor.on", "m.shibor.1w", "m.shibor.1m", "m.shibor.3m", "m.shibor.1y"],
    "startDate": "2025-01-01",
    "endDate": "2025-12-31"
})
print(f"Response code: {resp.get('code')}")
print(f"Data length: {len(resp.get('data', []))}")
if resp.get('data') and len(resp['data']) > 0:
    print(f"First item keys: {resp['data'][0].keys()}")
    print(f"First 3 items:")
    for item in resp['data'][:3]:
        print(f"  {item}")

print("\n" + "=" * 80)
print("C. GDP investigation - direct API calls with different metrics")
print("=" * 80)
print("\n1. Try macro/gdp with different metric names:")
for metrics in [
    ["gdp", "gdp_c", "gdp_i", "gdp_g", "gdp_ex"],
    ["q.gdp.t"],
    ["m.gdp.t"],
]:
    print(f"\n   Testing metrics: {metrics}")
    try:
        resp = client.query_api("macro/gdp", {
            "areaCode": "cn",
            "metricsList": metrics,
            "startDate": "2024-01-01",
            "endDate": "2024-12-31"
        })
        print(f"   Response code: {resp.get('code')}, data len: {len(resp.get('data', []))}")
    except Exception as e:
        print(f"   Exception: {e}")

print("\n2. Test working macro API - money-supply:")
resp = client.query_api("macro/money-supply", {
    "areaCode": "cn",
    "metricsList": ["m.m1.t", "m.m2.t", "m.m0.t"],
    "startDate": "2024-01-01",
    "endDate": "2024-12-31"
})
print(f"Response code: {resp.get('code')}")
print(f"Data length: {len(resp.get('data', []))}")
if resp.get('data') and len(resp['data']) > 0:
    print(f"First item keys: {resp['data'][0].keys()}")
    print(f"Sample: {resp['data'][0]}")

print("\n3. Test working macro API - price-index (CPI):")
resp = client.query_api("macro/price-index", {
    "areaCode": "cn",
    "metricsList": ["m.cpi.t"],
    "startDate": "2024-01-01",
    "endDate": "2024-12-31"
})
print(f"Response code: {resp.get('code')}")
print(f"Data length: {len(resp.get('data', []))}")
if resp.get('data') and len(resp['data']) > 0:
    print(f"First item keys: {resp['data'][0].keys()}")
    print(f"Sample: {resp['data'][0]}")

print("\n" + "=" * 80)
print("D. get_bond_yield - what does it return for shibor?")
print("=" * 80)
start = time.time()
try:
    df = ds.get_bond_yield("2025-01-01", "2025-12-31")
    elapsed = (time.time() - start) * 1000
    print(f"Success, Time: {elapsed:.1f}ms")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(df.head(3).to_string() if not df.empty else "EMPTY")
except Exception as e:
    elapsed = (time.time() - start) * 1000
    print(f"Failed: {e}, Time: {elapsed:.1f}ms")

print("\n" + "=" * 80)
print("E. get_gdp - dedicated method investigation")
print("=" * 80)
start = time.time()
try:
    df = ds.get_gdp("2020-01-01", "2024-12-31")
    elapsed = (time.time() - start) * 1000
    print(f"Success: {not df.empty}, Time: {elapsed:.1f}ms")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(df.head(3).to_string() if not df.empty else "EMPTY")
except Exception as e:
    elapsed = (time.time() - start) * 1000
    print(f"Failed: {e}, Time: {elapsed:.1f}ms")