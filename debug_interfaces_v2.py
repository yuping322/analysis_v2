#!/usr/bin/env python3
"""Debug script - run individually to avoid timeout"""

import time
import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

import pandas as pd
import akshare as ak

def test(name, fn, *args, timeout=30000, **kwargs):
    print(f"\n=== {name} ===")
    try:
        start = time.time()
        result = fn(*args, **kwargs)
        elapsed = (time.time() - start) * 1000
        print(f"OK: {elapsed:.0f}ms")
        if isinstance(result, pd.DataFrame):
            print(f"Shape: {result.shape}, Cols: {list(result.columns)}")
            if result.empty:
                print("EMPTY")
            else:
                print(result.head(2).to_string())
        elif isinstance(result, list):
            print(f"List len={len(result)}, first5={result[:5]}")
        else:
            print(f"Type: {type(result)}, Value: {result}")
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
    sys.stdout.flush()

# 1. get_top_shareholders - test the raw AKShare API first
print("\n=== RAW AKSHARE API TESTS ===")
try:
    print("Testing ak.stock_gdfx_free_holding_detail_em...")
    help_text = ak.stock_gdfx_free_holding_detail_em.__doc__
    print(f"Doc: {help_text[:500] if help_text else 'No doc'}")
except Exception as e:
    print(f"Error getting help: {e}")

# Try calling with correct params
print("\n--- Testing with no symbol kwarg ---")
try:
    df = ak.stock_gdfx_free_holding_detail_em("000001")
    print(f"Result shape: {df.shape if df is not None else 'None'}")
    if df is not None and not df.empty:
        print(f"Columns: {list(df.columns)}")
        print(df.head(3).to_string())
    else:
        print("Empty")
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")

# 2. get_institution_holdings - test AKShare stock_report_fund_hold
print("\n=== AKShare get_institution_holdings ===")
try:
    help_text = ak.stock_report_fund_hold.__doc__
    print(f"Doc: {help_text[:500] if help_text else 'No doc'}")
except Exception as e:
    print(f"Error getting help: {e}")

print("\n--- Testing stock_report_fund_hold ---")
try:
    df = ak.stock_report_fund_hold(symbol="机构持仓", date="20240331")
    print(f"Result shape: {df.shape if df is not None else 'None'}")
    if df is not None and not df.empty:
        print(f"Columns: {list(df.columns)}")
        print(df.head(3).to_string())
    else:
        print("Empty")
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")

# Try different symbol
print("\n--- Testing with symbol='' ---")
try:
    df = ak.stock_report_fund_hold(symbol="", date="20240331")
    print(f"Result: {df.shape if df is not None else 'None'}")
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")

# 3. get_shareholder_changes - test AKShare stock_shareholder_change_ths
print("\n=== AKShare get_shareholder_changes ===")
try:
    help_text = ak.stock_shareholder_change_ths.__doc__
    print(f"Doc: {help_text[:500] if help_text else 'No doc'}")
except Exception as e:
    print(f"Error getting help: {e}")

print("\n--- Testing stock_shareholder_change_ths ---")
try:
    df = ak.stock_shareholder_change_ths(symbol="000001")
    print(f"Result shape: {df.shape if df is not None else 'None'}")
    if df is not None and not df.empty:
        print(f"Columns: {list(df.columns)}")
        print(df.head(3).to_string())
    else:
        print("Empty")
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")

# 4. get_index_components - test ak.index_stock_cons
print("\n=== AKShare get_index_components ===")
try:
    df = ak.index_stock_cons(symbol="000300")
    print(f"Result shape: {df.shape if df is not None else 'None'}")
    if df is not None and not df.empty:
        print(f"Columns: {list(df.columns)}")
        print(df.head(5).to_string())
    else:
        print("Empty")
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")

# Try a different index symbol format
print("\n--- Try with 000300.XSHG format ---")
try:
    df = ak.index_stock_cons(symbol="000300")
    print(f"Result: {df.shape if df is not None else 'None'}")
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")

# 5. get_industry_daily - what fields?
print("\n=== get_industry_daily fields ===")
from analysis_v2.data.akshare_adapter import AKShareDataSource
ak_ds = AKShareDataSource()
try:
    df = ak_ds.get_industry_daily("银行", start_date="2024-01-01", end_date="2024-01-05")
    print(f"Shape: {df.shape}, Cols: {list(df.columns)}")
    if not df.empty:
        print(df.to_string())
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")

# 6. get_industry_classification - what fields?
print("\n=== get_industry_classification fields ===")
try:
    df = ak_ds.get_industry_classification(["000001.SZ", "000002.SZ"])
    print(f"Shape: {df.shape}, Cols: {list(df.columns)}")
    if not df.empty:
        print(df.to_string())
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")

# 7. get_concept_constituents - what fields?
print("\n=== get_concept_constituents fields ===")
from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource
em_ds = EastMoneyDataSource()
try:
    df = em_ds.get_concept_constituents("BK0840")
    print(f"Shape: {df.shape}, Cols: {list(df.columns)}")
    if not df.empty:
        print(df.head(5).to_string())
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")

print("\n=== DONE ===")