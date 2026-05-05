#!/usr/bin/env python
"""Debug script to test drawdown functions manually and find bugs."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd

# Setup data source context first
from analysis_v2.data.mock_data_source import MockDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext

ds = MockDataSource(seed=42)
DataSourceContext.set_data_source(ds)

from analysis_v2.risk.drawdown import (
    compute_drawdown,
    compute_max_drawdown,
    compute_recovery_time,
    monitor_drawdown_from_prices,
)


def test_1_integer_index_recovery():
    print("\n=== Test 1: Integer index recovery days ===")
    prices = pd.Series(
        [100, 95, 90, 95, 100, 98],
        index=[0, 1, 2, 3, 4, 5]
    )
    try:
        result = compute_max_drawdown(prices)
        print(f"Result: {result}")
        print(f"Recovery days type: {type(result['recovery_days'])}")
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


def test_2_unsorted_index():
    print("\n=== Test 2: Unsorted datetime index ===")
    prices = pd.Series(
        [100, 95, 105, 90, 110],
        index=pd.to_datetime([
            "2024-01-05", "2024-01-03", "2024-01-01", "2024-01-04", "2024-01-02"
        ])
    )
    try:
        result = compute_max_drawdown(prices)
        print(f"Result: {result}")
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


def test_3_partial_zero_prices():
    print("\n=== Test 3: Partial zero prices ===")
    prices = pd.Series(
        [100, 95, 0.0, 85, 90],
        index=pd.date_range("2024-01-01", periods=5)
    )
    try:
        dd = compute_drawdown(prices)
        print(f"Drawdown series:\n{dd}")
        mdd = compute_max_drawdown(prices)
        print(f"Max drawdown: {mdd}")
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


def test_4_single_price():
    print("\n=== Test 4: Single price ===")
    prices = pd.Series([100.0], index=[pd.Timestamp("2024-01-01")])
    try:
        dd = compute_drawdown(prices)
        print(f"Drawdown: {dd}")
        mdd = compute_max_drawdown(prices)
        print(f"Max drawdown: {mdd}")
        rt = compute_recovery_time(prices)
        print(f"Recovery time: {rt}")
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


def test_5_two_prices_down():
    print("\n=== Test 5: Two prices down ===")
    prices = pd.Series(
        [100, 95],
        index=pd.date_range("2024-01-01", periods=2)
    )
    try:
        mdd = compute_max_drawdown(prices)
        print(f"Max drawdown: {mdd}")
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


def test_6_multiindex():
    print("\n=== Test 6: MultiIndex ===")
    arrays = [
        ["AAPL", "AAPL", "AAPL"],
        pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
    ]
    index = pd.MultiIndex.from_arrays(arrays, names=("symbol", "date"))
    prices = pd.Series([100, 95, 98], index=index)
    try:
        dd = compute_drawdown(prices)
        print(f"Drawdown OK, type={type(dd)}")
    except Exception as e:
        print(f"compute_drawdown ERROR: {type(e).__name__}: {e}")

    try:
        mdd = compute_max_drawdown(prices)
        print(f"Max drawdown: {mdd}")
    except Exception as e:
        print(f"compute_max_drawdown ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


def test_7_zero_recovery_days_logic():
    print("\n=== Test 7: Recovery days with zero recovery ===")
    # This tests the specific line: recovery_days = int(recovery_idx.index[0]) - int(end_idx)
    prices = pd.Series(
        [100, 90, 95, 100, 98],
        index=[100, 101, 102, 103, 104]  # Large integer index
    )
    try:
        mdd = compute_max_drawdown(prices)
        print(f"Result: {mdd}")
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


def test_8_compute_recovery_time_edge_cases():
    print("\n=== Test 8: compute_recovery_time edge cases ===")

    # Case: All zeros
    print("\n--- All zeros ---")
    prices = pd.Series([0.0, 0.0, 0.0], index=pd.date_range("2024-01-01", periods=3))
    try:
        result = compute_recovery_time(prices)
        print(f"Result: {result}")
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")

    # Case: Two prices, down, no recovery
    print("\n--- Two prices down ---")
    prices = pd.Series([100, 90], index=pd.date_range("2024-01-01", periods=2))
    try:
        result = compute_recovery_time(prices)
        print(f"Result: {result}")
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")


if __name__ == "__main__":
    test_1_integer_index_recovery()
    test_2_unsorted_index()
    test_3_partial_zero_prices()
    test_4_single_price()
    test_5_two_prices_down()
    test_6_multiindex()
    test_7_zero_recovery_days_logic()
    test_8_compute_recovery_time_edge_cases()
    print("\n=== All tests complete ===")
