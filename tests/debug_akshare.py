#!/usr/bin/env python3
"""Debug script to test AKShare adapter interfaces and show actual return columns"""
import time
import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

from analysis_v2.data.akshare_adapter import AKShareDataSource

ak = AKShareDataSource()

def test_interface(name, func, *args, **kwargs):
    """Test an interface and show timing, columns, and sample data"""
    print(f"\n{'='*70}")
    print(f"INTERFACE: {name}")
    print(f"{'='*70}")
    try:
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = (time.time() - start) * 1000
        print(f"Time: {elapsed:.0f}ms")
        print(f"Type: {type(result).__name__}")

        if hasattr(result, 'dtypes'):
            print(f"Shape: {result.shape}")
            print(f"Columns: {list(result.columns)}")
            print(f"Dtypes:\n{result.dtypes}")
            if not result.empty:
                print(f"\nSample data (first 3 rows):")
                print(result.head(3).to_string())
            else:
                print("DataFrame is EMPTY")
        elif isinstance(result, dict):
            print(f"Keys: {list(result.keys())}")
            print(f"Values: {result}")
        elif isinstance(result, list):
            print(f"Length: {len(result)}")
            print(f"First 5 items: {result[:5]}")
        elif hasattr(result, '__len__'):
            print(f"Length: {len(result)}")
        else:
            print(f"Value: {result}")

        return elapsed, "OK", None
    except Exception as e:
        elapsed = (time.time() - start) * 1000
        print(f"Time: {elapsed:.0f}ms")
        print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return elapsed, "ERROR", str(e)

# Test each interface
print("Testing AKShare Adapter Interfaces")
print("="*70)

# 1. get_stock_daily
test_interface("get_stock_daily", ak.get_stock_daily, symbol="000001.SZ", count=1)

# 2. get_stock_minute
test_interface("get_stock_minute", ak.get_stock_minute, symbol="000001.SZ", date="2024-01-02", freq="5min")

# 3. get_valuation
test_interface("get_valuation", ak.get_valuation, symbol="000001.SZ")

# 4. get_financial (income statement)
test_interface("get_financial (income)", ak.get_financial, symbol="000001.SZ", table="income", period="quarterly")

# 5. get_money_flow
test_interface("get_money_flow", ak.get_money_flow, symbol="000001.SZ")

# 6. get_north_money
test_interface("get_north_money", ak.get_north_money)

# 7. get_trading_calendar
test_interface("get_trading_calendar", ak.get_trading_calendar, end_date="2024-01-10")

# 8. get_stock_info
test_interface("get_stock_info", ak.get_stock_info, symbol="000001.SZ")

# 9. get_industry_list
test_interface("get_industry_list", ak.get_industry_list, level="sw_l1")

# 10. get_macro_indicator (shibor)
test_interface("get_macro_indicator (shibor)", ak.get_macro_indicator, indicator_type="shibor")

print("\n" + "="*70)
print("All tests completed")
print("="*70)