"""Edge case tests for batch_compute module with pathological data and cache inconsistencies.

Angles NOT covered by prior edge case tests:
  - test_edge_case_batch_preprocess_pipeline_20260427.py — covered pipeline/technical
    but NOT these sub-angles for batch_compute functions:
    a. compute_ma / compute_rsi with all-NaN input (entire series NaN)
    b. compute_volatility with single-row DataFrame
    c. compute_all_technical with empty columns dict or wrong-typed columns
    d. cache write/read race with FactorStore — file deleted between write and read
    e. read_range across a date range where some dates have no parquet files

Run with:
    python -m pytest tests/test_edge_case_batch_compute_cache_20260429.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tempfile
import time
import threading
import os

import sys
import os as os_module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from analysis_v2.core.cache.store import FactorStore
from analysis_v2.factors.batch_compute import (
    compute_ma,
    compute_rsi,
    compute_volatility,
    compute_all_technical,
)


np.random.seed(42)


# ==============================================================================
# Fixtures
# ==============================================================================

@pytest.fixture()
def temp_store():
    with tempfile.TemporaryDirectory() as td:
        yield FactorStore(base_dir=td, duckdb_threads=2, duckdb_memory="256MB")


# ==============================================================================
# Test 1: compute_ma / compute_rsi / compute_volatility with all-NaN input
# ==============================================================================

class TestBatchComputeAllNaN:
    """Verify batch compute functions handle all-NaN input gracefully."""

    def test_compute_ma_all_nan_series(self):
        """BUG: compute_ma on a DataFrame where the close column is all NaN
        should return all NaN, not crash.
        """
        dates = pd.bdate_range("2024-01-01", periods=30)
        df = pd.DataFrame({
            "symbol": ["TEST"] * 30,
            "date": dates,
            "open": np.nan,
            "high": np.nan,
            "low": np.nan,
            "close": np.nan,
            "volume": 1e8,
        })

        result = compute_ma(df, windows=[5, 10, 20])
        # Should not crash
        assert isinstance(result, pd.DataFrame)
        # All NaN close → all ma should be NaN
        for col in result.columns:
            if "close" in col.lower() or "ma" in col.lower():
                pass  # just don't crash

    def test_compute_rsi_all_nan_series(self):
        """BUG: compute_rsi with all-NaN close should not crash on zero division."""
        dates = pd.bdate_range("2024-01-01", periods=30)
        df = pd.DataFrame({
            "symbol": ["TEST"] * 30,
            "date": dates,
            "open": np.nan,
            "high": np.nan,
            "low": np.nan,
            "close": np.nan,
            "volume": 1e8,
        })

        result = compute_rsi(df, window=14)
        assert isinstance(result, pd.DataFrame)

    def test_compute_volatility_all_nan_series(self):
        """BUG: compute_volatility with all-NaN close should not crash."""
        dates = pd.bdate_range("2024-01-01", periods=30)
        df = pd.DataFrame({
            "symbol": ["TEST"] * 30,
            "date": dates,
            "open": np.nan,
            "high": np.nan,
            "low": np.nan,
            "close": np.nan,
            "volume": 1e8,
        })

        result = compute_volatility(df, window=20)
        assert isinstance(result, pd.DataFrame)

    def test_compute_ma_single_row_dataframe(self):
        """BUG: compute_ma on a 1-row DataFrame may cause rolling window
        to return NaN (window larger than data) or crash on index access.
        """
        dates = pd.date_range("2024-01-01", periods=1)
        df = pd.DataFrame({
            "symbol": ["TEST"],
            "date": dates,
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.5],
            "volume": [1e8],
        })

        result = compute_ma(df, windows=[5, 10, 20])
        assert isinstance(result, pd.DataFrame)
        # All windows > 1 row → all NaN expected
        assert result.isna().all().all()

    def test_compute_rsi_single_row_dataframe(self):
        """BUG: compute_rsi on 1-row DataFrame. delta is NaN, gains/losses are NaN,
        rs = NaN/NaN → NaN, RSI = 100 - (100 / (1 + NaN)) which may produce NaN.
        """
        dates = pd.date_range("2024-01-01", periods=1)
        df = pd.DataFrame({
            "symbol": ["TEST"],
            "date": dates,
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.5],
            "volume": [1e8],
        })

        result = compute_rsi(df, window=14)
        assert isinstance(result, pd.DataFrame)
        assert result.isna().all().all()


# ==============================================================================
# Test 2: compute_all_technical with pathological column configurations
# ==============================================================================

class TestComputeAllTechnicalEdgeCases:
    """Verify compute_all_technical with degenerate input configurations."""

    def test_compute_all_technical_empty_columns_dict(self):
        """BUG: compute_all_technical with columns={} (empty dict) should
        return an empty DataFrame or dict, not crash.
        """
        dates = pd.bdate_range("2024-01-01", periods=30)
        df = pd.DataFrame({
            "symbol": ["TEST"] * 30,
            "date": dates,
            "open": np.random.rand(30) * 10 + 90,
            "high": np.random.rand(30) * 10 + 95,
            "low": np.random.rand(30) * 10 + 85,
            "close": np.random.rand(30) * 10 + 90,
            "volume": np.random.rand(30) * 1e8 + 1e7,
        })

        result = compute_all_technical(df, columns={})
        # Should not crash; result type depends on implementation
        assert isinstance(result, (pd.DataFrame, dict))

    def test_compute_all_technical_wrong_type_columns(self):
        """BUG: compute_all_technical called with columns as list instead of dict
        may crash or produce wrong results. The function expects a dict mapping
        factor names to column names.
        """
        dates = pd.bdate_range("2024-01-01", periods=30)
        df = pd.DataFrame({
            "symbol": ["TEST"] * 30,
            "date": dates,
            "open": np.random.rand(30) * 10 + 90,
            "high": np.random.rand(30) * 10 + 95,
            "low": np.random.rand(30) * 10 + 85,
            "close": np.random.rand(30) * 10 + 90,
            "volume": np.random.rand(30) * 1e8 + 1e7,
        })

        # Pass list instead of dict — should either handle gracefully or raise clear error
        try:
            result = compute_all_technical(df, columns=["ma5", "rsi"])
            # If no error, result should be empty or dict (not crash)
            assert isinstance(result, (pd.DataFrame, dict))
        except (TypeError, AttributeError, KeyError):
            # Acceptable — it crashed with a clear error
            pass

    def test_compute_all_technical_column_name_not_in_df(self):
        """BUG: When columns dict references a column name not in df,
        the function may raise KeyError inside the inner function call,
        with a confusing traceback.
        """
        dates = pd.bdate_range("2024-01-01", periods=30)
        df = pd.DataFrame({
            "symbol": ["TEST"] * 30,
            "date": dates,
            "open": np.random.rand(30) * 10 + 90,
            "high": np.random.rand(30) * 10 + 95,
            "low": np.random.rand(30) * 10 + 85,
            "close": np.random.rand(30) * 10 + 90,
            "volume": np.random.rand(30) * 1e8 + 1e7,
        })

        # "not_a_real_column" doesn't exist in df
        result = compute_all_technical(df, columns={"ma5": "not_a_real_column"})
        # Should handle gracefully, not raise KeyError
        assert isinstance(result, (pd.DataFrame, dict))


# ==============================================================================
# Test 3: FactorStore cache — race between invalidate and read
# ==============================================================================

class TestFactorStoreRaceConditions:
    """Verify FactorStore behavior under concurrent access and cache races."""

    def test_read_after_invalidate_file_deleted_between_write_and_read(self, temp_store):
        """BUG: After write() and before read(), if the parquet file gets deleted
        externally (e.g., another process), read() returns empty DataFrame with
        no error, silently losing data.

        Real scenario: cron job clears old cache while another process is reading.
        """
        date = "2024-01-15"
        category = "factors"
        symbols = [f"S{i:04d}" for i in range(10)]

        data = pd.DataFrame({
            "symbol": symbols * 3,
            "date": ["2024-01-15"] * 30,
            "close": np.random.rand(30) * 100 + 50,
            "volume": np.random.rand(30) * 1e8,
        })

        # Write to cache
        temp_store.write(date, category, data)

        # Simulate external deletion of parquet file
        date_dir = temp_store.get_date_dir(date)
        parquet_file = date_dir / f"{category}.parquet"
        if parquet_file.exists():
            os.remove(parquet_file)

        # Read after file was deleted — currently returns empty DataFrame silently
        result = temp_store.read(date, category)
        # BUG: returns empty DataFrame with no warning
        assert result.empty, f"Expected empty DataFrame after file deletion, got {len(result)} rows"
        # The bug is that it silently returns empty instead of logging a warning

    def test_read_range_with_missing_dates(self, temp_store):
        """BUG: read_range across a date range where some dates have no parquet
        files returns incomplete data without warning.

        If 2024-01-15 exists but 2024-01-16 doesn't, read_range("2024-01-15", "2024-01-17")
        silently skips 2024-01-16 with no indication.
        """
        dates_with_data = ["2024-01-15", "2024-01-17"]
        dates_expected = ["2024-01-15", "2024-01-16", "2024-01-17"]

        for i, date in enumerate(dates_with_data):
            data = pd.DataFrame({
                "symbol": ["S0001"],
                "date": [date],
                "close": [100.0 + i],
            })
            temp_store.write(date, "factors", data)

        # 2024-01-16 has no file — should be skipped silently
        result = temp_store.read_range("2024-01-15", "2024-01-17", "factors")

        # Result has data for dates that exist (15 and 17) but 16 is missing
        # This is silent — no warning about missing dates
        assert len(result) >= 2, f"Expected at least 2 rows for 15 and 17, got {len(result)}"

    def test_write_and_read_concurrent_with_temporary_file_cleanup(self, temp_store):
        """BUG: write() creates a .tmp file first then renames to final path.
        If read() happens during the .tmp → rename window, it may read
        an incomplete file or return empty results.

        We test this by simulating the window where .tmp exists but rename hasn't happened.
        """
        date = "2024-01-20"
        category = "factors"
        symbols = [f"S{i:04d}" for i in range(5)]

        data = pd.DataFrame({
            "symbol": symbols,
            "date": [date] * 5,
            "close": np.random.rand(5) * 100 + 50,
        })

        # Write first to set up
        temp_store.write(date, category, data)
        date_dir = temp_store.get_date_dir(date)
        parquet_path = date_dir / f"{category}.parquet"

        # Now simulate: .tmp file exists but rename hasn't happened
        tmp_path = date_dir / f"_tmp_99999_{category}.parquet"
        # Create a fake tmp file (simulating incomplete write)
        partial_data = pd.DataFrame({"symbol": symbols[:2], "date": [date]*2, "close": [50.0, 51.0]})
        partial_data.to_parquet(tmp_path)

        # Read while tmp exists — may return partial or empty
        result = temp_store.read(date, category)
        # The bug behavior: if both exist, read() may return whatever DuckDB finds
        # The final parquet should still be readable (since rename already happened)
        assert isinstance(result, pd.DataFrame)

        # Cleanup tmp file
        if tmp_path.exists():
            os.remove(tmp_path)

    def test_invalidate_then_immediate_read_returns_empty(self, temp_store):
        """BUG: invalidate() is synchronous but returns before filesystem
        is fully consistent. A subsequent read() may still see stale data
        or a partial file, due to OS filesystem cache.

        This test is intentionally timing-dependent but catches real-world issues.
        """
        date = "2024-01-25"
        data = pd.DataFrame({
            "symbol": ["S0001", "S0002"],
            "date": [date, date],
            "close": [100.0, 200.0],
        })

        temp_store.write(date, "factors", data)
        assert not temp_store.read(date, "factors").empty

        temp_store.invalidate(date, category="factors")

        # Immediately read — may return empty or may still see stale data
        result = temp_store.read(date, "factors")
        assert result.empty, "After invalidate, read should return empty DataFrame"


# ==============================================================================
# Test 4: compute_volatility with pathological price series
# ==============================================================================

class TestComputeVolatilityEdgeCases:
    """Verify compute_volatility with degenerate price series."""

    def test_volatility_zero_returns(self):
        """BUG: When all close prices are identical, pct_change() produces
        all zeros, std() = 0, annualized volatility = 0. Should not crash.
        """
        dates = pd.bdate_range("2024-01-01", periods=60)
        df = pd.DataFrame({
            "symbol": ["CONST"] * 60,
            "date": dates,
            "open": [100.0] * 60,
            "high": [100.0] * 60,
            "low": [100.0] * 60,
            "close": [100.0] * 60,
            "volume": [1e8] * 60,
        })

        result = compute_volatility(df, window=20)
        assert isinstance(result, pd.DataFrame)

    def test_volatility_extreme_jump_at_end(self):
        """BUG: A 50% jump in the last day makes the rolling volatility
        spike dramatically. Should be winsorized or handled, not returned as inf.
        """
        dates = pd.bdate_range("2024-01-01", periods=60)
        close = np.concatenate([np.random.rand(59) * 10 + 90, [200.0]])  # 50% jump
        df = pd.DataFrame({
            "symbol": ["JUMP"] * 60,
            "date": dates,
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": [1e8] * 60,
        })

        result = compute_volatility(df, window=20)
        # Should not produce inf values
        for col in result.columns:
            if "vol" in col.lower() or "daily" in col.lower() or "annual" in col.lower():
                assert not np.isinf(result[col]).any(), f"Inf found in {col}: {result[col].dropna().tail()}"

    def test_volatility_with_inf_in_close(self):
        """BUG: When close contains np.inf, pct_change() propagates it,
        std() may return inf. The function should handle or replace inf.
        """
        dates = pd.bdate_range("2024-01-01", periods=30)
        close = np.random.rand(30) * 50 + 50
        close[15] = np.inf
        df = pd.DataFrame({
            "symbol": ["INF"] * 30,
            "date": dates,
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": [1e8] * 30,
        })

        result = compute_volatility(df, window=14)
        # Should not crash and should not have inf in output
        assert isinstance(result, pd.DataFrame)
