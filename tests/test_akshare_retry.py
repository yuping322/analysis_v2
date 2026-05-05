"""Retry empty interface tests with better parameters

Note: This is a standalone script, not a pytest test module.
Run directly: python tests/test_akshare_retry.py
"""
import sys
import signal
import time
from typing import Any, Dict, Tuple

import pandas as pd

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")

from analysis_v2.data.akshare_adapter import AKShareDataSource

import pytest
pytestmark = pytest.mark.skip(reason="Standalone script, not a pytest test module")


class TimeoutError(Exception):
    pass


def timeout_handler(signum, frame):
    raise TimeoutError()


def test_interface(ds, name: str, call_fn, timeout_sec: int = 20):
    try:
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout_sec)
        start = time.time()
        try:
            result = call_fn()
        except TimeoutError:
            signal.alarm(0)
            return "⚠️ Timeout", f"exceeded {timeout_sec}s"
        except Exception as e:
            signal.alarm(0)
            raise
        finally:
            signal.alarm(0)
        
        elapsed = time.time() - start
        
        if result is None:
            return "⚠️ Empty", "returned None"
        
        if isinstance(result, pd.DataFrame):
            if result.empty:
                return "⚠️ Empty", f"DataFrame is empty"
            return "✅", f"({len(result)}, {len(result.columns)}) in {elapsed:.1f}s"
        elif isinstance(result, list):
            if len(result) == 0:
                return "⚠️ Empty", f"list is empty"
            return "✅", f"({len(result)},) in {elapsed:.1f}s"
        elif isinstance(result, dict):
            if len(result) == 0:
                return "⚠️ Empty", f"dict is empty"
            if result and isinstance(list(result.values())[0], pd.DataFrame):
                return "✅", f"dict of {len(result)} DataFrames in {elapsed:.1f}s"
            return "✅", f"({len(result)},) in {elapsed:.1f}s"
        elif isinstance(result, pd.DatetimeIndex):
            return "✅", f"({len(result)},) in {elapsed:.1f}s"
        return "❌", f"unexpected type {type(result).__name__}"
            
    except Exception as e:
        signal.alarm(0)
        return "❌", f"{type(e).__name__}: {str(e)[:60]}"


def main():
    ds = AKShareDataSource()
    
    print("=" * 80)
    print("RETRAYING EMPTY INTERFACES WITH BETTER PARAMETERS")
    print("=" * 80)
    
    # These were empty - retry with different params
    retry_tests = [
        # get_stock_minute - use a recent trading date
        ("get_stock_minute (retry)", lambda: ds.get_stock_minute("000001.XSHE", "2024-12-20")),
        
        # get_index_daily - use different index or date range
        ("get_index_daily (retry with date range)", lambda: ds.get_index_daily("000300.XSHG", start_date="2024-01-01", end_date="2024-12-31")),
        
        # get_dividend - use a stock known to have dividends
        ("get_dividend (retry)", lambda: ds.get_dividend("000001.XSHE")),
        
        # get_ah_premium - use correct params (no start/end_date)
        ("get_ah_premium (retry)", lambda: ds.get_ah_premium("000001", start_date="2023-01-01", end_date="2024-01-01")),
        
        # get_dragon_tiger_list - use a recent trading date (2024-12-20)
        ("get_dragon_tiger_list (retry)", lambda: ds.get_dragon_tiger_list("2024-12-20")),
        
        # get_limit_up_pool - use a recent date
        ("get_limit_up_pool (retry)", lambda: ds.get_limit_up_pool("2024-12-20")),
        
        # get_limit_down_pool - use a recent date
        ("get_limit_down_pool (retry)", lambda: ds.get_limit_down_pool("2024-12-20")),
        
        # get_limit_list - use a wide date range
        ("get_limit_list (retry)", lambda: ds.get_limit_list("000001.XSHE", start_date="2024-01-01", end_date="2024-12-31")),
        
        # get_block_deal - use date range
        ("get_block_deal (retry)", lambda: ds.get_block_deal("000001.XSHE", start_date="2024-01-01", end_date="2024-12-31")),
        
        # get_equity_pledge - try different stock
        ("get_equity_pledge (retry)", lambda: ds.get_equity_pledge("000002.XSHE")),
        
        # get_restricted_release - use date range
        ("get_restricted_release (retry)", lambda: ds.get_restricted_release(start_date="2024-01-01", end_date="2024-12-31")),
        
        # get_performance_forecast - use a different stock
        ("get_performance_forecast (retry)", lambda: ds.get_performance_forecast("000002.XSHE")),
        
        # get_institution_holdings - try different stock
        ("get_institution_holdings (retry)", lambda: ds.get_institution_holdings("000002.XSHE")),
        
        # get_name_history - use a stock that changed names
        ("get_name_history (retry)", lambda: ds.get_name_history("000001.XSHE")),
        
        # get_etf_hist - use correct symbol format (without .XSHG)
        ("get_etf_hist (retry)", lambda: ds.get_etf_hist("510300", start_date="2024-01-01", end_date="2024-06-01")),
        
        # get_convert_bond_hist - use correct symbol
        ("get_convert_bond_hist (retry)", lambda: ds.get_convert_bond_hist("113050")),
        
        # get_concept_list - retry (network issue)
        ("get_concept_list (retry)", lambda: ds.get_concept_list()),
        
        # get_concept_constituents - retry (network issue)
        ("get_concept_constituents (retry)", lambda: ds.get_concept_constituents("人工智能")),
        
        # get_st_stocks - retry (network issue)
        ("get_st_stocks (retry)", lambda: ds.get_st_stocks()),
        
        # get_lof_list - retry (network issue)
        ("get_lof_list (retry)", lambda: ds.get_lof_list()),
        
        # get_pmi_index - retry
        ("get_pmi_index (retry)", lambda: ds.get_pmi_index()),
        
        # get_gdp - retry
        ("get_gdp (retry)", lambda: ds.get_gdp()),
        
        # get_crude_oil - retry
        ("get_crude_oil (retry)", lambda: ds.get_crude_oil()),
        
        # get_currency_exchange_rate - retry
        ("get_currency_exchange_rate (retry)", lambda: ds.get_currency_exchange_rate()),
        
        # get_top10_float_shareholders - use different stock
        ("get_top10_float_shareholders (retry)", lambda: ds.get_top10_float_shareholders("000002.XSHE")),
    ]
    
    results = {}
    for name, fn in retry_tests:
        status, detail = test_interface(ds, name, fn)
        results[name] = f"{status} - {detail}"
        print(f"{name}: {status} - {detail}")
        time.sleep(0.5)
    
    print("=" * 80)
    return results


if __name__ == "__main__":
    main()