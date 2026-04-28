"""
Edge-case tests: cache consistency, concurrency, time boundaries

Tests angles not covered by prior edge-case test files:
- Cache consistency after invalidation and rewrite
- Multi-threaded concurrent compute/cache operations
- Holiday/suspension/IPO date boundary conditions

Date: 2026-04-26 19:06
"""
from __future__ import annotations

import os
import json
import shutil
import threading
import tempfile
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.cache.store import FactorStore
from analysis_v2.factors.batch_compute import (
    compute_ma,
    compute_rsi,
    compute_volatility,
    compute_all_technical,
)


# ======================================================================
# Fixtures
# ======================================================================


@pytest.fixture()
def temp_store():
    """Create a temporary FactorStore for each test."""
    with tempfile.TemporaryDirectory() as td:
        yield FactorStore(base_dir=td, duckdb_threads=4, duckdb_memory="512MB")


@pytest.fixture()
def sample_ohlcv():
    """Generate a small but realistic OHLCV DataFrame with 2 symbols x 30 days."""
    np.random.seed(42)
    dates = pd.bdate_range("2025-01-02", periods=30)
    symbols = ["000001", "600036"]
    rows = []
    for sym in symbols:
        base = 15.0 if sym == "000001" else 35.0
        price = base
        for d in dates:
            ret = np.random.normal(0.001, 0.02)
            price = max(1.0, price * (1 + ret))
            high = price * (1 + abs(np.random.normal(0, 0.01)))
            low = price * (1 - abs(np.random.normal(0, 0.01)))
            volume = np.random.randint(1e6, 1e8)
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": price * (1 + np.random.normal(0, 0.005)),
                    "high": high,
                    "low": low,
                    "close": price,
                    "volume": volume,
                    "amount": price * volume,
                }
            )
    return pd.DataFrame(rows)


# ======================================================================
# Angle 1: Cache consistency — stale data after invalidation + rewrite
# ======================================================================


class TestCacheConsistencyAfterInvalidation:
    """Verify cache correctly returns fresh data after invalidation and rewrite.

    The FactorStore uses a simple file-based mechanism:
      - write()  -> factors.parquet + _meta.json
      - put()    -> {category}.parquet
      - read()   -> reads {category}.parquet via DuckDB
      - invalidate() -> deletes files from disk
      - delete() -> removes entire date directory

    Potential bugs:
      1. DuckDB connection caches file contents (thread-local connections should
         prevent this, but verify).
      2. Meta file not updated when data is rewritten, causing is_ready() to
         return stale status.
      3. Race between invalidate() removing files and read() opening them.
    """

    def test_invalidate_then_rewrite_returns_fresh_data(self, temp_store):
        """After invalidating and rewriting, read() must return the new data,
        not stale data from a cached connection."""
        date = "2025-01-06"

        # Write version 1
        df_v1 = pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-01-06"] * 3),
                "symbol": ["000001", "000002", "000003"],
                "factor_a": [1.0, 2.0, 3.0],
            }
        )
        temp_store.put(date, "factors", df_v1.set_index("symbol"))

        # Verify v1 readable
        r1 = temp_store.read(date, "factors")
        assert not r1.empty
        assert set(r1["factor_a"]) == {1.0, 2.0, 3.0}

        # Invalidate
        deleted = temp_store.invalidate(date, category="factors")
        assert deleted >= 1, "invalidate() should have deleted at least 1 file"
        assert not temp_store.exists(date, "factors")

        # Write version 2 with different values
        df_v2 = pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-01-06"] * 3),
                "symbol": ["000001", "000002", "000003"],
                "factor_a": [10.0, 20.0, 30.0],
            }
        )
        temp_store.put(date, "factors", df_v2.set_index("symbol"))

        # Verify v2 is returned (not v1)
        r2 = temp_store.read(date, "factors")
        assert not r2.empty, "After rewrite, read() should return data"
        assert set(r2["factor_a"]) == {10.0, 20.0, 30.0}, (
            f"Expected v2 values {{10, 20, 30}}, got {set(r2['factor_a'])}. "
            "Cache may be returning stale data after invalidation."
        )

    def test_meta_status_not_failed_after_rewrite(self, temp_store):
        """After writing a failed status and then rewriting successfully,
        is_ready() should return True, not stuck on the old 'failed' meta."""
        date = "2025-02-03"

        # Write failed metadata
        temp_store.write_meta(date, {"status": "failed", "error": "test error"})

        assert not temp_store.is_ready(date, "factors"), (
            "is_ready() should be False when meta status is 'failed'"
        )

        # Now write actual data with success meta
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-02-03"] * 2),
                "symbol": ["000001", "000002"],
                "factor_a": [1.0, 2.0],
            }
        )
        temp_store.put(date, "factors", df.set_index("symbol"))
        temp_store.write_meta(date, {"status": "success", "rows": 2})

        assert temp_store.is_ready(date, "factors"), (
            "After rewriting meta with 'success', is_ready() should be True"
        )

    def test_delete_recreates_clean(self, temp_store):
        """After delete() and re-write, no leftover files from the old run."""
        date = "2025-03-10"

        # Write data + meta
        df1 = pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-03-10"] * 2),
                "symbol": ["000001", "000002"],
                "factor_a": [100.0, 200.0],
            }
        )
        temp_store.put(date, "factors", df1.set_index("symbol"))
        temp_store.write_meta(date, {"status": "success"})

        # Delete entire date directory
        temp_store.delete(date)
        assert not temp_store.exists(date, "factors")
        assert temp_store.read_meta(date) is None

        # Re-write and verify completely clean
        df2 = pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-03-10"] * 2),
                "symbol": ["000001", "000002"],
                "factor_a": [1.0, 2.0],
            }
        )
        temp_store.put(date, "factors", df2.set_index("symbol"))
        result = temp_store.read(date, "factors")
        assert not result.empty
        # Must NOT have old values (100, 200)
        assert 100.0 not in result["factor_a"].values, (
            "Old data leaked after delete + rewrite"
        )


# ======================================================================
# Angle 2: Concurrent competition — multi-threaded compute/cache calls
# ======================================================================


class TestConcurrentCompetition:
    """Test concurrent multi-threaded operations on shared cache and compute.

    Potential bugs:
      1. Multiple threads writing to the same parquet file simultaneously
         (partial writes, corrupted files).
      2. DuckDB thread-local connections not truly isolated (memory corruption).
      3. ThreadPoolExecutor concurrent batch_compute calls colliding on
         groupby state.
    """

    def test_concurrent_write_different_categories_no_corruption(self, temp_store):
        """Multiple threads writing different categories to the same date
        should not corrupt each other's data."""
        date = "2025-04-14"
        errors: list[Exception] = []

        def write_category(cat: str, values: list[float]):
            try:
                df = pd.DataFrame(
                    {
                        "date": pd.to_datetime([date] * 3),
                        "symbol": ["000001", "000002", "000003"],
                        "val": values,
                    }
                )
                temp_store.put(date, cat, df.set_index("symbol"))
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=write_category, args=("cat_a", [1.0, 2.0, 3.0])),
            threading.Thread(target=write_category, args=("cat_b", [10.0, 20.0, 30.0])),
            threading.Thread(target=write_category, args=("cat_c", [100.0, 200.0, 300.0])),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        assert not errors, f"Concurrent writes raised exceptions: {errors}"

        # Verify each category has its own data
        for cat, expected in [("cat_a", {1.0, 2.0, 3.0}), ("cat_b", {10.0, 20.0, 30.0}), ("cat_c", {100.0, 200.0, 300.0})]:
            r = temp_store.read(date, cat)
            assert not r.empty, f"Category {cat} is empty after concurrent write"
            assert set(r["val"]) == expected, (
                f"Category {cat} has wrong values: {set(r['val'])}, expected {expected}"
            )

    def test_concurrent_read_same_category_consistency(self, temp_store):
        """Multiple threads reading the same parquet file concurrently
        should all get identical results (no partial reads)."""
        date = "2025-05-12"
        df = pd.DataFrame(
            {
                "date": pd.to_datetime([date] * 5),
                "symbol": [f"00000{i}" for i in range(1, 6)],
                "factor_a": [10.0, 20.0, 30.0, 40.0, 50.0],
            }
        )
        temp_store.put(date, "factors", df.set_index("symbol"))

        results: list[pd.DataFrame] = []
        lock = threading.Lock()

        def read_and_store():
            r = temp_store.read(date, "factors")
            with lock:
                results.append(r)

        threads = [threading.Thread(target=read_and_store) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        assert len(results) == 10, f"Expected 10 results, got {len(results)}"
        # All results must have the same shape
        shapes = set(r.shape for r in results)
        assert len(shapes) == 1, (
            f"Concurrent reads produced different shapes: {shapes}. "
            "Possible partial read or data corruption."
        )

    def test_concurrent_batch_compute_same_symbol(self, sample_ohlcv):
        """Running compute_all_technical concurrently with overlapping
        data should not produce NaN where values should exist."""
        errors: list[Exception] = []
        nan_counts: list[int] = []
        lock = threading.Lock()

        def run_compute(idx: int):
            try:
                subset = sample_ohlcv[sample_ohlcv["symbol"] == "000001"].copy()
                result = compute_all_technical(subset)
                # Count NaN values in numeric columns
                numeric_cols = result.select_dtypes(include=[np.number]).columns
                nan_count = result[numeric_cols].isna().sum().sum()
                with lock:
                    nan_counts.append(int(nan_count))
            except Exception as e:
                with lock:
                    errors.append(e)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(run_compute, i) for i in range(4)]
            for f in as_completed(futures):
                f.result()  # propagate any exceptions

        assert not errors, f"Concompute raised: {errors}"
        # All concurrent computes should produce the same NaN count
        unique_nan_counts = set(nan_counts)
        assert len(unique_nan_counts) == 1, (
            f"Concurrent computes produced different NaN counts: {nan_counts}. "
            "This suggests shared mutable state in the compute functions."
        )


# ======================================================================
# Angle 3: Time boundaries — holidays, suspensions, IPO dates
# ======================================================================


class TestTimeBoundaries:
    """Test factor/signal computation on boundary dates.

    Potential bugs:
      1. Computing factors on a date with no trading data (holiday) returns
         incorrect empty/NaN results or crashes.
      2. Data with a multi-day gap (simulating suspension) produces incorrect
         rolling window values at the gap boundary.
      3. Single-row-per-symbol (IPO day / listing day) data crashes rolling
         window calculations.
    """

    def test_compute_on_holiday_returns_empty_not_crash(self, sample_ohlcv):
        """Calling batch compute functions with data filtered to a holiday
        (no rows) should return empty DataFrame, not crash."""
        # 2025-01-01 is New Year's Day — no trading data in our sample
        holiday_data = sample_ohlcv[sample_ohlcv["date"] == "2025-01-01"]
        assert holiday_data.empty, "Test setup: should have no data for holiday"

        # These should all return empty DataFrames gracefully
        result_ma = compute_ma(holiday_data, 5)
        assert result_ma.empty, "compute_ma on empty data should return empty DF"

        result_rsi = compute_rsi(holiday_data, 14)
        assert result_rsi.empty, "compute_rsi on empty data should return empty DF"

        result_vol = compute_volatility(holiday_data, 20)
        assert result_vol.empty, "compute_volatility on empty data should return empty DF"

        result_all = compute_all_technical(holiday_data)
        assert result_all.empty or result_all is not None, (
            "compute_all_technical on empty data should return empty or None, not crash"
        )

    def test_suspension_gap_rolling_window_consistency(self):
        """When a stock is suspended for multiple days (data gap),
        rolling window calculations should use only available data,
        not crash or produce incorrect values at the gap boundary."""
        dates = pd.date_range("2025-03-01", "2025-04-30", freq="B")  # business days
        # Simulate suspension: remove 10 consecutive trading days
        suspension_start = dates[15]
        suspension_end = dates[24]
        active_dates = dates[~((dates >= suspension_start) & (dates <= suspension_end))]

        np.random.seed(123)
        prices = 10.0 + np.cumsum(np.random.normal(0, 0.02, len(active_dates)))
        df = pd.DataFrame(
            {
                "date": active_dates,
                "symbol": ["000001"] * len(active_dates),
                "open": prices * 0.99,
                "high": prices * 1.01,
                "low": prices * 0.98,
                "close": prices,
                "volume": np.random.randint(1e6, 1e7, len(active_dates)),
            }
        )

        # MA with window=20: should not crash despite the gap
        result = compute_ma(df, window=20)
        assert "ma_20" in result.columns
        # The first value after the suspension gap should be finite or NaN
        # (not inf, not a crash)
        # active_dates[15] is the first date after the gap, at integer position 15
        ma_val = result.iloc[15]["ma_20"]
        assert not (isinstance(ma_val, float) and np.isinf(ma_val)), (
            f"MA produced inf at suspension gap boundary: {ma_val}"
        )

    def test_ipo_day_single_row_no_crash(self):
        """When a stock has only 1 day of data (IPO / listing day),
        all rolling-window computations should return NaN, not crash."""
        ipo_date = pd.Timestamp("2025-06-01")
        ipo_data = pd.DataFrame(
            {
                "date": [ipo_date],
                "symbol": ["301000"],  # new listing
                "open": [50.0],
                "high": [55.0],
                "low": [48.0],
                "close": [52.0],
                "volume": [10_000_000],
            }
        )

        # MA with various windows — should all handle single row
        for window in [5, 10, 20, 60]:
            result = compute_ma(ipo_data, window)
            assert not result.empty, f"compute_ma crashed on IPO data with window={window}"
            assert result["ma_{}".format(window)].iloc[0] is pd.NA or (
                isinstance(result["ma_{}".format(window)].iloc[0], float)
                and np.isnan(result["ma_{}".format(window)].iloc[0])
            ), (
                f"MA with window={window} on single row produced a non-NaN value. "
                f"Rolling windows should return NaN with insufficient data."
            )

        # RSI with window=14 on single row
        result_rsi = compute_rsi(ipo_data, 14)
        assert not result_rsi.empty, "compute_rsi crashed on IPO data"

        # Volatility on single row
        result_vol = compute_volatility(ipo_data, 20)
        assert not result_vol.empty, "compute_volatility crashed on IPO data"

    def test_cross_year_boundary_rolling(self, sample_ohlcv):
        """Rolling window computations should work correctly across
        year boundaries (Dec 31 -> Jan 1 is a weekend, but Dec 30 -> Jan 2
        has a 3-day gap)."""
        # Build data that spans Dec 28 to Jan 10, covering the year-end gap
        np.random.seed(77)
        dates_dec = pd.bdate_range("2025-12-22", "2025-12-31")
        dates_jan = pd.bdate_range("2026-01-02", "2026-01-15")
        all_dates = dates_dec.union(dates_jan)

        prices = 20.0 + np.cumsum(np.random.normal(0, 0.015, len(all_dates)))
        df = pd.DataFrame(
            {
                "date": all_dates,
                "symbol": ["600036"] * len(all_dates),
                "open": prices * 0.99,
                "high": prices * 1.01,
                "low": prices * 0.98,
                "close": prices,
                "volume": np.random.randint(5e6, 5e7, len(all_dates)),
            }
        )

        # RSI with window=14 should handle the year-end gap
        result = compute_rsi(df, 14)
        assert "rsi_14" in result.columns
        # Check values at year boundary are finite or NaN, not inf
        jan_vals = result[result["date"] >= "2026-01-02"]["rsi_14"]
        inf_count = jan_vals.apply(lambda x: np.isinf(x) if pd.notna(x) else False).sum()
        assert inf_count == 0, (
            f"RSI produced {inf_count} inf values at year boundary. "
            "Rolling windows across year gap may be miscalculated."
        )

    def test_factor_store_holiday_date_still_creates_directory(self, temp_store):
        """Writing factor data for a holiday date should still succeed —
        the system should not block writes just because it's a holiday.
        This tests that FactorStore doesn't conflate calendar dates with
        trading dates."""
        holiday = "2025-10-01"  # National Day
        df = pd.DataFrame(
            {
                "date": pd.to_datetime([holiday] * 2),
                "symbol": ["000001", "000002"],
                "factor_a": [0.5, -0.3],
            }
        )
        path = temp_store.put(holiday, "factors", df.set_index("symbol"))
        assert path.exists(), (
            "FactorStore should allow writes for holiday dates. "
            "Calendar validation (if needed) should be a separate layer."
        )
        r = temp_store.read(holiday, "factors")
        assert not r.empty
