#!/usr/bin/env python3
"""Debug script for remaining untested interfaces"""

import time
import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

import pandas as pd
import akshare as ak

from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource
from analysis_v2.data.lixinger_adapter import LixingerDataSource

ak_ds = AKShareDataSource()
em_ds = EastMoneyDataSource()
lx_ds = LixingerDataSource()

def investigate(name, fn, *args, **kwargs):
    print(f"\n{'='*70}")
    print(f"INTERFACE: {name}")
    print(f"Args: {args}, Kwargs: {kwargs}")
    print(f"{'='*70}")
    try:
        start = time.time()
        result = fn(*args, **kwargs)
        elapsed = (time.time() - start) * 1000
        print(f"Status: OK, Time: {elapsed:.0f}ms")
        if isinstance(result, pd.DataFrame):
            print(f"Shape: {result.shape}")
            print(f"Columns: {list(result.columns)}")
            if not result.empty:
                print(f"\nSample (first 3 rows):")
                print(result.head(3).to_string())
            else:
                print("EMPTY DataFrame")
        elif isinstance(result, list):
            print(f"List length: {len(result)}")
            print(f"First 5: {result[:5]}")
        elif isinstance(result, dict):
            print(f"Dict keys: {list(result.keys())}")
        else:
            print(f"Type: {type(result)}, Value: {result}")
        return result
    except Exception as e:
        elapsed = (time.time() - start) * 1000
        print(f"Status: EXCEPTION, Time: {elapsed:.0f}ms")
        print(f"Error: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return None

print("="*70)
print("DEBUGGING 7 INTERFACES")
print("="*70)

# 1. get_top_shareholders - EastMoney returned OK but empty
print("\n\n" + "="*70)
print("1. get_top_shareholders - EastMoney (should be empty)")
print("="*70)
result = investigate("get_top_shareholders (EM)", em_ds.get_top_shareholders, "000001.SZ")
# Let's also try with AKShare directly
print("\n--- AKShare raw API test ---")
try:
    df = ak.stock_gdfx_free_holding_detail_em(symbol="000001")
    print(f"ak.stock_gdfx_free_holding_detail_em returned: shape={df.shape if df is not None else 'None'}")
    if df is not None and not df.empty:
        print(f"Columns: {list(df.columns)}")
        print(df.head(3).to_string())
except Exception as e:
    print(f"Error: {e}")

# 2. get_institution_holdings - EastMoney "not supported"
print("\n\n" + "="*70)
print("2. get_institution_holdings - EastMoney (NotImplementedError)")
print("="*70)
investigate("get_institution_holdings (EM)", em_ds.get_institution_holdings, "000001.SZ")
# Check AKShare version
print("\n--- AKShare version ---")
result_ak = investigate("get_institution_holdings (AK)", ak_ds.get_institution_holdings, "000001.SZ")

# 3. get_shareholder_changes - EastMoney "not supported"
print("\n\n" + "="*70)
print("3. get_shareholder_changes - EastMoney (NotImplementedError)")
print("="*70)
investigate("get_shareholder_changes (EM)", em_ds.get_shareholder_changes, "000001.SZ")
# Check AKShare version
print("\n--- AKShare version ---")
result_ak = investigate("get_shareholder_changes (AK)", ak_ds.get_shareholder_changes, "000001.SZ")

# 4. get_index_components - AKShare returned empty
print("\n\n" + "="*70)
print("4. get_index_components - AKShare (empty result)")
print("="*70)
result = investigate("get_index_components (AK)", ak_ds.get_index_components, "000300.XSHG", date="2024-01-02")
print("\n--- Direct AKShare API test ---")
try:
    df = ak.index_stock_cons(symbol="000300")
    print(f"ak.index_stock_cons returned: shape={df.shape if df is not None else 'None'}")
    if df is not None and not df.empty:
        print(f"Columns: {list(df.columns)}")
        print(df.head(5).to_string())
    else:
        print("Empty result")
except Exception as e:
    print(f"Error: {e}")

# Try with different date (recent)
print("\n--- Try with recent date ---")
try:
    df = ak.index_stock_cons(symbol="000300")
    print(f"ak.index_stock_cons(symbol='000300') returned shape={df.shape if df is not None else 'None'}")
    if df is not None and not df.empty:
        print(f"Columns: {list(df.columns)}")
        print(df.head(3).to_string())
except Exception as e:
    print(f"Error: {e}")

# 5. get_industry_daily - AKShare worked (5694ms) - what fields?
print("\n\n" + "="*70)
print("5. get_industry_daily - AKShare (worked, what fields?)")
print("="*70)
result = investigate("get_industry_daily (AK)", ak_ds.get_industry_daily, "银行", start_date="2024-01-01", end_date="2024-01-10")

# 6. get_industry_classification - AKShare worked (308ms) - what fields?
print("\n\n" + "="*70)
print("6. get_industry_classification - AKShare (worked, what fields?)")
print("="*70)
result = investigate("get_industry_classification (AK)", ak_ds.get_industry_classification, symbols=["000001.SZ", "000002.SZ"])

# 7. get_concept_constituents - EastMoney worked (8376ms) - what fields?
print("\n\n" + "="*70)
print("7. get_concept_constituents - EastMoney (worked, what fields?)")
print("="*70)
result = investigate("get_concept_constituents (EM)", em_ds.get_concept_constituents, "BK0840")

print("\n\n" + "="*70)
print("ALL INVESTIGATIONS COMPLETE")
print("="*70)