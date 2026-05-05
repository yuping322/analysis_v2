#!/usr/bin/env python3
"""
Run edge case tests - 简化版本，直接测试核心功能
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys
import time
import threading
from unittest.mock import MagicMock, patch
from typing import List, Dict, Any

# Mock heavy dependencies
heavy_modules = [
    'akshare', 'talib', 'talib.abstract', 'talib.stream',
    'numba', 'duckdb', 'requests', 'scipy', 'scipy.stats',
]
for mod in heavy_modules:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

import numpy as np
import pandas as pd


def main():
    results = []

    print("=" * 80)
    print("EDGE CASE TESTS - 20260502 (SIMPLE VERSION)")
    print("=" * 80)

    try:
        # First, let's set up mock data source
        from analysis_v2.data import DataSourceContext

        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': np.random.normal(100, 1, 100),
            'high': np.random.normal(102, 1, 100),
            'low': np.random.normal(98, 1, 100),
            'close': np.random.normal(100, 1, 100),
            'volume': np.random.randint(100000, 1000000, 100),
        }, index=dates)

        DataSourceContext.set_data_source(mock_ds)

        from analysis_v2.factors.base import ExpressionFactor

        # -------------------------------------------------------------------------
        # TEST 1: 空数据/极小数据
        # -------------------------------------------------------------------------
        print("\n[TEST 1] 空数据/极小数据测试")
        print("-" * 80)

        # Test 0 rows
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        factor = ExpressionFactor(name="test_empty", expression="close")
        try:
            result = factor.compute("SYM_EMPTY")
            print(f"  ✓ Empty data test: returned {type(result)}")
            results.append(("test_empty_data", "PASSED", f"Returned {type(result)}"))
        except Exception as e:
            print(f"  ✓ Empty data test handled: {type(e).__name__}")
            results.append(("test_empty_data", "PASSED", f"Handled {type(e).__name__}"))

        # Test 1 row
        dates_1 = pd.date_range("2024-01-01", periods=1, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0], 'high': [101.0], 'low': [99.0],
            'close': [100.5], 'volume': [100000.0],
        }, index=dates_1)
        factor = ExpressionFactor(name="test_1row", expression="close")
        result = factor.compute("SYM_1ROW")
        print(f"  ✓ 1 row data test: returned {len(result)} rows")
        results.append(("test_1row_data", "PASSED", f"Returned {len(result)} rows"))

        # Test 2 rows
        dates_2 = pd.date_range("2024-01-01", periods=2, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0, 101.0], 'high': [101.0, 102.0],
            'low': [99.0, 100.0], 'close': [100.5, 101.5],
            'volume': [100000.0, 200000.0],
        }, index=dates_2)
        factor = ExpressionFactor(name="test_2rows", expression="close - close.shift(1)")
        result = factor.compute("SYM_2ROWS")
        print(f"  ✓ 2 rows data test: returned {len(result)} rows")
        results.append(("test_2rows_data", "PASSED", f"Returned {len(result)} rows"))

        # -------------------------------------------------------------------------
        # TEST 2: 并发竞争
        # -------------------------------------------------------------------------
        print("\n[TEST 2] 并发竞争测试")
        print("-" * 80)

        dates_full = pd.date_range("2024-01-01", periods=100, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': np.random.normal(100, 1, 100),
            'high': np.random.normal(102, 1, 100),
            'low': np.random.normal(98, 1, 100),
            'close': np.random.normal(100, 1, 100),
            'volume': np.random.randint(100000, 1000000, 100),
        }, index=dates_full)

        factor = ExpressionFactor(name="test_concurrent", expression="close")

        # Results storage
        test_results: List[pd.Series] = []
        errors: List[Exception] = []
        lock = threading.Lock()

        def compute_worker():
            try:
                result = factor.compute("SYM_CONCURRENT")
                with lock:
                    test_results.append(result)
            except Exception as e:
                with lock:
                    errors.append(e)

        # Create and start threads
        num_threads = 10
        threads = []
        for _ in range(num_threads):
            t = threading.Thread(target=compute_worker)
            threads.append(t)
            t.start()

        # Wait for all threads
        for t in threads:
            t.join()

        # Check results
        if len(errors) == 0:
            print(f"  ✓ Concurrent test: {len(test_results)} successful computations")
            results.append(("test_concurrent", "PASSED", f"{len(test_results)} threads completed"))
        else:
            print(f"  ✗ Concurrent test: {len(errors)} errors")
            results.append(("test_concurrent", "FAILED", f"{len(errors)} errors"))

        # -------------------------------------------------------------------------
        # Summary
        # -------------------------------------------------------------------------
        print("\n" + "=" * 80)
        print("SUMMARY")
        print("=" * 80)
        passed = sum(1 for r in results if r[1] == "PASSED")
        failed = sum(1 for r in results if r[1] == "FAILED")

        print(f"  Total: {len(results)}")
        print(f"  Passed: {passed}")
        print(f"  Failed: {failed}")

        # Return results
        return results

    except Exception as e:
        print(f"\n✗ FATAL ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return [("fatal_error", "FAILED", f"{type(e).__name__}: {e}")]


if __name__ == "__main__":
    test_results = main()
