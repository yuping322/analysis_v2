"""
Edge case tests for StoreManager (daily_job/store/manager.py)
Test angles:
1. Cache consistency - does cache invalidate after writing?
2. Concurrent reads/writes - thread safety
3. Empty data handling
"""
import os
import tempfile
import threading
import time
from pathlib import Path

import pandas as pd
import pytest

# from analysis_v2.daily_job.store.manager import StoreManager
from analysis_v2.daily_job.store.schemas import get_table_schema


@pytest.fixture
def temp_store_dir():
    """Temporary directory for store manager."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


def test_store_cache_consistency(temp_store_dir):
    """
    Test 1: Cache consistency - does cache invalidate after writing data?
    This ensures readers get fresh data after writes instead of stale cache.
    """
    manager = StoreManager(temp_store_dir)
    table = "trading_calendar"
    assert get_table_schema(table) is not None

    # Initial write
    df1 = pd.DataFrame({"date": [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")]})
    manager.write(table, df1)

    # Read once to cache it
    result1 = manager.read(table)
    assert len(result1) == 2

    # Write new data (should invalidate cache)
    df2 = pd.DataFrame({"date": [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-03")]})
    manager.write(table, df2)

    # Read again - should get new data, not stale cache!
    result2 = manager.read(table)
    assert len(result2) == 3, "Cache wasn't invalidated after write!"


def test_store_empty_data(temp_store_dir):
    """
    Test 2: Empty DataFrame handling - does it skip writes and return empty correctly?
    """
    manager = StoreManager(temp_store_dir)
    table = "trading_calendar"

    # Write empty
    df_empty = pd.DataFrame(columns=["date"])
    write_result = manager.write(table, df_empty)
    assert write_result is None, "Should skip writing empty DataFrame"

    # Read empty
    read_result = manager.read(table)
    assert read_result.empty, "Should return empty DataFrame"

    # Write some data then try to write empty again
    df_some = pd.DataFrame({"date": [pd.Timestamp("2026-01-01")]})
    manager.write(table, df_some)
    result1 = manager.read(table)
    assert len(result1) == 1
    manager.write(table, df_empty)
    result2 = manager.read(table)
    assert len(result2) == 1, "Writing empty shouldn't erase existing data!"


def test_store_concurrent_reads(temp_store_dir):
    """
    Test 3: Concurrent read access - can multiple threads safely read?
    """
    manager = StoreManager(temp_store_dir)
    table = "trading_calendar"

    # Pre-write some data
    df_base = pd.DataFrame({"date": pd.date_range("2026-01-01", "2026-01-30", freq="D")})
    manager.write(table, df_base)

    # Shared flags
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
    start_time = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    end_time = time.time()

    # Check results
    assert len(errors) == 0, f"Concurrent reads had errors: {errors}"
    assert success_count[0] == num_threads * 50, "Not all reads succeeded"


def test_store_concurrent_read_write(temp_store_dir):
    """
    Test 4 (bonus): Concurrent read/write - what happens when writing while reading?
    """
    manager = StoreManager(temp_store_dir)
    table = "trading_calendar"

    # Prep some data
    df_initial = pd.DataFrame({"date": pd.date_range("2026-01-01", "2026-01-10", freq="D")})
    manager.write(table, df_initial)

    errors = []
    stop_flag = [False]
    write_completed = [False]
    last_read_result = [None]

    def writer_worker():
        try:
            time.sleep(0.05)  # Wait a little for readers to start
            for i in range(20):
                new_date = pd.Timestamp("2026-01-11") + pd.Timedelta(days=i)
                df_new = pd.DataFrame({"date": pd.date_range("2026-01-01", new_date, freq="D")})
                manager.write(table, df_new)
                time.sleep(0.01)
            write_completed[0] = True
        except Exception as e:
            errors.append(f"Writer: {str(e)}")
        finally:
            stop_flag[0] = True

    def reader_worker():
        try:
            while not stop_flag[0]:
                result = manager.read(table)
                last_read_result[0] = len(result)
                time.sleep(0.005)
        except Exception as e:
            errors.append(f"Reader: {str(e)}")

    # Launch
    threads = [
        threading.Thread(target=writer_worker),
        threading.Thread(target=reader_worker),
        threading.Thread(target=reader_worker),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Check
    assert len(errors) == 0, f"Concurrent read/write had errors: {errors}"
    assert write_completed[0] is True, "Writer didn't complete"
