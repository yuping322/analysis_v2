#!/usr/bin/env python3
"""Quick debug - API signatures only"""

import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

import inspect
import akshare as ak

# Check actual function signatures
funcs = [
    'stock_gdfx_free_holding_detail_em',
    'stock_gdfx_free_top_10_em',
    'stock_report_fund_hold',
    'stock_shareholder_change_ths',
    'index_stock_cons',
    'stock_board_industry_index_ths',
    'stock_profile_cninfo',
    'stock_board_concept_cons_em',
]

print("=== AKShare API Function Signatures ===\n")
for name in funcs:
    try:
        fn = getattr(ak, name)
        sig = inspect.signature(fn)
        doc = fn.__doc__ or "No doc"
        # Get first 200 chars of doc
        doc_preview = doc[:200].replace('\n', ' ')
        print(f"{name}")
        print(f"  Signature: {sig}")
        print(f"  Doc: {doc_preview}")
        print()
    except Exception as e:
        print(f"{name}: ERROR - {e}\n")

# Also check what params each function accepts
print("\n=== Detailed param inspection ===\n")
for name in funcs:
    try:
        fn = getattr(ak, name)
        sig = inspect.signature(fn)
        params = list(sig.parameters.keys())
        print(f"{name}: params = {params}")
    except Exception as e:
        print(f"{name}: ERROR - {e}")