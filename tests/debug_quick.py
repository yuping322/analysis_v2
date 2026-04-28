#!/usr/bin/env python3
"""Quick test for each interface - minimal output"""

import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

import time
import pandas as pd
import akshare as ak

from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource

ak_ds = AKShareDataSource()
em_ds = EastMoneyDataSource()

def quick_test(name, fn, *args, **kwargs):
    try:
        start = time.time()
        result = fn(*args, **kwargs)
        elapsed = (time.time() - start) * 1000
        if isinstance(result, pd.DataFrame):
            status = f"OK - shape={result.shape}, cols={list(result.columns)[:5]}"
        elif isinstance(result, list):
            status = f"OK - len={len(result)}"
        else:
            status = f"OK - type={type(result).__name__}"
        print(f"{name}: {status} ({elapsed:.0f}ms)")
        return True
    except Exception as e:
        print(f"{name}: ERROR - {type(e).__name__}: {e}")
        return False

print("=== Testing 7 interfaces ===\n")

# 1. get_top_shareholders - raw API test (no symbol param!)
print("1. get_top_shareholders - raw API tests:")
print("   - ak.stock_gdfx_free_holding_detail_em(date='20240331')")
try:
    start = time.time()
    df = ak.stock_gdfx_free_holding_detail_em(date='20240331')
    elapsed = (time.time() - start) * 1000
    print(f"     Result: shape={df.shape}, cols={list(df.columns)[:6]}")
except Exception as e:
    print(f"     Error: {e}")

print("   - ak.stock_gdfx_free_top_10_em(symbol='sh000001')")
try:
    start = time.time()
    df = ak.stock_gdfx_free_top_10_em(symbol='sh000001', date='20240930')
    elapsed = (time.time() - start) * 1000
    print(f"     Result: shape={df.shape}, cols={list(df.columns)[:6]}")
    if not df.empty:
        print(f"     Sample: {df.head(2).to_dict()}")
except Exception as e:
    print(f"     Error: {e}")

# 2. get_institution_holdings - test
print("\n2. get_institution_holdings:")
quick_test("   AKShare", ak_ds.get_institution_holdings, "000001.SZ")

# 3. get_shareholder_changes - test
print("\n3. get_shareholder_changes:")
quick_test("   AKShare", ak_ds.get_shareholder_changes, "000001.SZ")
# Also test raw THS API
print("   - ak.stock_shareholder_change_ths(symbol='000001')")
try:
    start = time.time()
    df = ak.stock_shareholder_change_ths(symbol='000001')
    elapsed = (time.time() - start) * 1000
    print(f"     Result: shape={df.shape}, cols={list(df.columns)[:6]}")
except Exception as e:
    print(f"     Error: {e}")

# 4. get_index_components - test different symbols
print("\n4. get_index_components:")
# Try different index symbols
for sym in ["000300", "000300.XSHG", "399639"]:
    print(f"   - ak.index_stock_cons(symbol='{sym}')")
    try:
        start = time.time()
        df = ak.index_stock_cons(symbol=sym)
        elapsed = (time.time() - start) * 1000
        if df.empty:
            print(f"     EMPTY ({elapsed:.0f}ms)")
        else:
            print(f"     shape={df.shape}, cols={list(df.columns)[:5]} ({elapsed:.0f}ms)")
    except Exception as e:
        print(f"     Error: {e}")

# 5. get_industry_daily - show fields
print("\n5. get_industry_daily:")
quick_test("   AKShare", ak_ds.get_industry_daily, "银行", start_date="2024-01-02", end_date="2024-01-05")

# 6. get_industry_classification - show fields
print("\n6. get_industry_classification:")
quick_test("   AKShare", ak_ds.get_industry_classification, symbols=["000001.SZ", "000002.SZ"])

# 7. get_concept_constituents - show fields
print("\n7. get_concept_constituents:")
quick_test("   EastMoney", em_ds.get_concept_constituents, "BK0840")
# Test with concept name instead of code
print("   - ak.stock_board_concept_cons_em(symbol='融资融券')")
try:
    start = time.time()
    df = ak.stock_board_concept_cons_em(symbol='融资融券')
    elapsed = (time.time() - start) * 1000
    print(f"     Result: shape={df.shape}, cols={list(df.columns)[:6]}")
except Exception as e:
    print(f"     Error: {e}")

print("\n=== Done ===")