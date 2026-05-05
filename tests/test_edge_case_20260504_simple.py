"""
Simple standalone test script for StoreManager (no pytest required)
"""
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import pandas as pd

# Add repo root to path
repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

try:
    from analysis_v2.daily_job.store.manager import StoreManager
    from analysis_v2.daily_job.store.schemas import get_table_schema
    print("✓ Imports successful!")
except ImportError as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)


def run_tests():
    print("\n=== Test 1: Cache Consistency ===")
    test1_passed = False
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = StoreManager(tmpdir)
            table = "trading_calendar"

            # Initial write
            df1 = pd.DataFrame({"date": [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")]})
            manager.write(table, df1)

            # Read once to cache
            result1 = manager.read(table)
            assert len(result1) == 2, f"Expected 2 rows, got {len(result1)}"
            print(f"  Read initial: {len(result1)} rows")

            # Write new data
            df2 = pd.DataFrame({"date": [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-03")]})
            manager.write(table, df2)

            # Read again
            result2 = manager.read(table)
            assert len(result2) == 3, f"Expected 3 rows, got {len(result2)} (cache wasn't invalidated!)"
            print(f"  Read after write: {len(result2)} rows")
            test1_passed = True
            print("  ✓ Test 1 passed!")
    except Exception as e:
        print(f"  ✗ Test 1 failed: {e}")

    print("\n=== Test 2: Empty Data Handling ===")
    test2_passed = False
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = StoreManager(tmpdir)
            table = "trading_calendar"

            # Write empty
            df_empty = pd.DataFrame(columns=["date"])
            write_result = manager.write(table, df_empty)
            assert write_result is None, "Should skip writing empty DataFrame"
            print("  Write empty: skipped, correct")

            # Read empty
            read_result = manager.read(table)
            assert read_result.empty, "Should return empty DataFrame"
            print("  Read empty: correct")

            # Write some then write empty
            df_some = pd.DataFrame({"date": [pd.Timestamp("2026-01-01")]})
            manager.write(table, df_some)
            result1 = manager.read(table)
            assert len(result1) == 1, f"Expected 1 row, got {len(result1)}"
            manager.write(table, df_empty)
            result2 = manager.read(table)
            assert len(result2) == 1, f"Writing empty shouldn't erase existing data! Got {len(result2)}"
            test2_passed = True
            print("  ✓ Test 2 passed!")
    except Exception as e:
        print(f"  ✗ Test 2 failed: {e}")

    print("\n=== Test 3: Concurrent Reads ===")
    test3_passed = False
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = StoreManager(tmpdir)
            table = "trading_calendar"

            # Pre-write data
            df_base = pd.DataFrame({"date": pd.date_range("2026-01-01", "2026-01-30", freq="D")})
            manager.write(table, df_base)

            errors = []
            success_count = [0]
            num_threads = 20

            def reader_worker():
                try:
                    for _ in range(50):
                        result = manager.read(table, limit=10)
                        assert not result.empty, "Read returned empty"
                        success_count[0] += 1
                except Exception as e:
                    errors.append(str(e))

            # Launch threads
            threads = [threading.Thread(target=reader_worker) for _ in range(num_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert len(errors) == 0, f"Concurrent reads had errors: {errors}"
            assert success_count[0] == num_threads * 50, f"Not all reads succeeded: {success_count[0]}/{num_threads*50}"
            test3_passed = True
            print("  ✓ Test 3 passed!")
    except Exception as e:
        print(f"  ✗ Test 3 failed: {e}")

    print("\n=== Summary ===")
    total = 3
    passed = sum([test1_passed, test2_passed, test3_passed])
    print(f"Passed: {passed}/{total}")
    return passed == total


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
