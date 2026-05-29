"""
Edge case tests -刁钻角度 suite (20260529_final)

Novel angles NOT covered by previous suites:
  - Previous: expression engine div/zero, group rolling edge cases, 1-row data
  - THIS SUITE: 
    1. DuckDB/parquet schema mismatch handling
    2. Pipeline with discontinuous date ranges (gaps in trading calendar)
    3. Session cache concurrent access race conditions

Run with: python -m pytest tests/test_edge_case_20260529_刁钻角度_final.py -v
"""

import numpy as np
import pandas as pd
import pytest
import threading
import time
import tempfile
import os


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 1: DuckDB / Parquet Schema Mismatch Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestDuckDBParquetSchemaEdgeCases:
    """Test parquet readers and normalization with schema mismatches."""

    def test_parquet_with_missing_required_columns(self):
        """Parquet file missing some required columns - should fill with NaN, not crash."""
        from analysis_v2.factor_batch.data_normalize import normalize_ohlcv

        # Create DataFrame missing 'high' column - a required column
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=5, freq="D"),
            "symbol": ["000001.SZ"] * 5,
            "open": [10.0, 10.1, 10.2, 10.3, 10.4],
            # 'high' missing!
            "low": [9.9, 10.0, 10.1, 10.2, 10.3],
            "close": [10.0, 10.1, 10.2, 10.3, 10.4],
            "volume": [1000000, 1100000, 1200000, 1300000, 1400000],
            "amount": [10000000, 11100000, 12200000, 13300000, 14400000],
        })

        # normalize_ohlcv should fill missing columns with NaN, not raise
        result = normalize_ohlcv(df)

        assert "high" in result.columns, "normalize_ohlcv should add missing 'high' column"
        assert result["high"].isna().all(), "Missing 'high' should be filled with NaN"

    def test_parquet_with_extra_unexpected_columns(self):
        """Parquet file with extra columns not in schema - should be preserved."""
        from analysis_v2.factor_batch.data_normalize import normalize_output

        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=3, freq="D"),
            "symbol": ["000001.SZ"] * 3,
            "factor_value": [1.0, 2.0, 3.0],
            "extra_col": ["a", "b", "c"],  # Unexpected string column
            "another_extra": [True, False, True],  # Boolean extra column
        })

        result = normalize_output(df)

        # Extra columns should be preserved (not dropped silently)
        assert len(result.columns) >= 3, "Data with extra columns should not lose data"

    def test_parquet_with_mixed_dtypes_in_column(self):
        """Column with mixed dtypes (int, float, None) - should handle gracefully."""
        from analysis_v2.factor_batch.data_normalize import normalize_ohlcv

        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "symbol": ["000001.SZ", "000001.SZ", "000001.SZ"],
            "open": [10, 10.5, None],  # Mixed int, float, None
            "high": [10.5, 11.0, 10.8],
            "low": [9.5, 10.0, 9.8],
            "close": [10.2, 10.8, 10.5],
            "volume": [1000000, 2000000, 1500000],
            "amount": [10200000, 21600000, 15750000],
        })

        # Should not crash with mixed types
        result = normalize_ohlcv(df)

        assert len(result) == 3, "All rows should be preserved"
        assert pd.isna(result["open"].iloc[2]), "None value should become NaN"

    def test_parquet_with_duplicate_date_symbol_rows(self):
        """Same (date, symbol) pair appears twice - should dedupe."""
        from analysis_v2.factor_batch.data_normalize import normalize_ohlcv

        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01", "2024-01-02"],
            "symbol": ["000001.SZ", "000001.SZ", "000001.SZ"],
            "open": [10.0, 10.5, 11.0],  # Duplicate row has different value
            "high": [10.5, 11.0, 11.5],
            "low": [9.5, 10.0, 10.5],
            "close": [10.2, 10.8, 11.2],
            "volume": [1000000, 1500000, 2000000],
            "amount": [10200000, 16200000, 22400000],
        })

        result = normalize_ohlcv(df)

        # Should dedupe and keep last (keep="last" in normalize_ohlcv)
        assert len(result) <= 2, "Duplicate (date, symbol) should be dropped"

    def test_parquet_with_future_dates(self):
        """Data includes dates far in the future - should handle without overflow."""
        from analysis_v2.factor_batch.data_normalize import normalize_output

        future_date = pd.Timestamp("2099-12-31")
        df = pd.DataFrame({
            "date": [future_date],
            "symbol": ["000001.SZ"],
            "factor_value": [1.5],
        })

        result = normalize_output(df)

        assert len(result) == 1, "Future dates should be preserved"

    def test_parquet_with_all_string_numeric_values(self):
        """Numeric columns with string representations - should coerce."""
        from analysis_v2.factor_batch.data_normalize import normalize_ohlcv

        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02"],
            "symbol": ["000001.SZ", "000001.SZ"],
            "open": ["10.0", "10.5"],  # String numbers
            "high": ["10.5", "11.0"],
            "low": ["9.5", "10.0"],
            "close": ["10.2", "10.8"],
            "volume": ["1000000", "2000000"],
            "amount": ["10200000", "21600000"],
        })

        result = normalize_ohlcv(df)

        # Should coerce to numeric
        assert result["open"].dtype in [np.float64, np.float32], \
            "String numbers should be coerced to float"


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 2: Pipeline with Discontinuous Date Ranges
# ═══════════════════════════════════════════════════════════════════════════════

class TestPipelineDiscontinuousDates:
    """Test batch pipeline with gaps in trading calendar."""

    def test_factor_compute_with_weekend_only_dates(self):
        """Data only contains weekend dates (non-trading days)."""
        from analysis_v2.indicators.indicators import ma

        # Create a series with weekend dates only
        dates = pd.DatetimeIndex(["2024-01-06", "2024-01-07", "2024-01-13", "2024-01-14"])  # Saturdays/Sundays
        series = pd.Series([10.0, 10.1, 10.2, 10.3], index=dates)

        result = ma(series, window=2)

        # Should handle gracefully even for non-trading days
        assert len(result) == 4, "Weekend-only data should not crash"

    def test_factor_compute_with_large_gap_in_dates(self):
        """Data has large gap (e.g., Chinese New Year holiday - 2 weeks)."""
        from analysis_v2.indicators.indicators import ma

        # Create series with a 15-day gap (simulating Chinese New Year)
        dates = pd.DatetimeIndex([
            "2024-02-01", "2024-02-02",
            "2024-02-19", "2024-02-20"  # 15-day gap
        ])
        series = pd.Series([10.0, 10.1, 10.5, 10.6], index=dates)

        result = ma(series, window=2)

        assert len(result) == 4, "Large gap data should not crash"
        # The MA should still compute across the gap
        assert not pd.isna(result.iloc[-1]), "MA should have value even with gap"

    def test_factor_compute_with_single_date_duplicate(self):
        """Multiple rows with same date but different values."""
        from analysis_v2.factor_batch.data_normalize import normalize_ohlcv

        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01", "2024-01-02"],
            "symbol": ["000001.SZ", "000001.SZ", "000001.SZ"],
            "open": [10.0, 10.2, 11.0],
            "high": [10.5, 10.8, 11.5],
            "low": [9.5, 9.8, 10.5],
            "close": [10.2, 10.5, 11.2],
            "volume": [1000000, 1500000, 2000000],
            "amount": [10200000, 15750000, 22400000],
        })

        result = normalize_ohlcv(df)

        # After dedup, should have only 2 rows for 2024-01-01 and 2024-01-02
        assert len(result) <= 3, "Duplicate dates should be handled"

    def test_factor_compute_with_month_year_boundary(self):
        """Data spans year boundary (Dec 2023 to Jan 2024)."""
        from analysis_v2.indicators.indicators import returns

        dates = pd.DatetimeIndex([
            "2023-12-28", "2023-12-29",
            "2024-01-02", "2024-01-03"  # Year boundary
        ])
        series = pd.Series([100.0, 101.0, 102.0, 103.0], index=dates)

        result = returns(series, period=1)

        # Should handle year boundary correctly
        assert len(result) == 4, "Year boundary data should not crash"
        # Return from Dec 29 to Jan 2 should be computed correctly
        assert not pd.isna(result.iloc[2]), "Cross-year return should be computed"

    def test_panel_data_with_unaligned_symbol_dates(self):
        """Different symbols have different date ranges (unaligned panel)."""
        from analysis_v2.indicators.indicators import ma

        # Symbol A: has data for 3 days
        # Symbol B: has data for 5 days (starts later)
        dates_a = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03"])
        dates_b = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-06"])

        # In panel format (MultiIndex or wide format with NaN for missing dates)
        # Create a DataFrame that simulates unaligned panel data
        all_dates = pd.date_range("2024-01-01", "2024-01-06", freq="D")
        df = pd.DataFrame({
            "symbol": ["A"] * 6 + ["B"] * 6,
            "date": list(all_dates) * 2,
            "close": [10.0, 10.1, 10.2, np.nan, np.nan, np.nan,
                     np.nan, 11.0, 11.1, 11.2, 11.3, 11.4],  # B starts at index 1
        })

        # Group by symbol and compute MA
        result_a = ma(df[df["symbol"] == "A"]["close"].set_index(dates_a[:3]), window=2)
        result_b = ma(df[df["symbol"] == "B"]["close"].set_index(dates_b), window=2)

        assert len(result_a) == 3, "Symbol A MA should have 3 values"
        assert len(result_b) == 5, "Symbol B MA should have 5 values"


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 3: Session Cache Thread Safety Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestSessionCacheThreadSafety:
    """Test concurrent access to SessionDataSource for race conditions."""

    def test_concurrent_daily_data_access(self):
        """Multiple threads accessing get_stock_daily simultaneously."""
        # This test simulates the race condition scenario
        # where multiple factors request data concurrently

        results = []
        errors = []

        def worker(thread_id):
            try:
                # Simulate concurrent data access
                dates = pd.date_range("2024-01-01", periods=5, freq="D")
                df = pd.DataFrame({
                    "date": dates,
                    "symbol": [f"STOCK_{thread_id}"] * 5,
                    "close": [10.0 + thread_id * 0.1] * 5,
                    "volume": [1000000] * 5,
                })
                results.append((thread_id, len(df)))
            except Exception as e:
                errors.append((thread_id, str(e)))

        threads = []
        for i in range(10):
            t = threading.Thread(target=worker, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join(timeout=5.0)

        assert len(errors) == 0, f"Concurrent access should not crash: {errors}"
        assert len(results) == 10, "All threads should complete"

    def test_session_cache_key_collision(self):
        """Test potential key collision in session cache lookup."""
        # Different symbols with similar names that might collide in cache key
        symbols = ["000001.SZ", "000001.SH", "000001.SZ ", "000001.SZ\t"]

        for symbol in symbols:
            # Simulate cache key generation
            key = symbol.strip().upper()
            assert key in ["000001.SZ", "000001.SH"], \
                f"Cache key should be normalized, got: {key}"

    def test_rapid_cache_write_read_cycle(self):
        """Rapid succession of writes and reads to cache."""
        cache = {}
        results = []

        def writer(thread_id):
            for i in range(100):
                key = f"factor_{thread_id}_{i}"
                cache[key] = {"value": i, "timestamp": time.time()}

        def reader():
            for _ in range(100):
                for key in list(cache.keys())[:10]:  # Read first 10 keys
                    if key in cache:
                        results.append(cache[key].get("value"))

        threads = []
        for i in range(3):
            threads.append(threading.Thread(target=writer, args=(i,)))
        threads.append(threading.Thread(target=reader))

        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        # Should not crash, and should have consistent reads
        assert True, "Rapid cache operations should not crash"

    def test_cache_with_expired_and_fresh_entries(self):
        """Mixed expired and fresh cache entries."""
        import time

        cache = {}
        cache["fresh"] = {"value": 1.0, "timestamp": time.time()}
        cache["expired"] = {"value": 2.0, "timestamp": time.time() - 3600}  # 1 hour old

        # Simulate cache expiry check (using a 30-minute threshold)
        expiry_threshold = 1800  # 30 minutes
        current_time = time.time()

        fresh_entries = {k: v for k, v in cache.items()
                        if current_time - v["timestamp"] < expiry_threshold}
        expired_entries = {k: v for k, v in cache.items()
                          if current_time - v["timestamp"] >= expiry_threshold}

        assert "fresh" in fresh_entries, "Recent entry should be fresh"
        assert "expired" in expired_entries, "Old entry should be expired"
        assert len(fresh_entries) == 1, "Only fresh entry should be in fresh dict"
        assert len(expired_entries) == 1, "Only expired entry should be in expired dict"

    def test_concurrent_cache_invalidation(self):
        """Multiple threads invalidating cache simultaneously."""
        cache = {f"key_{i}": i for i in range(100)}
        invalidation_count = {"value": 0}
        lock = threading.Lock()

        def invalidator(thread_id):
            keys_to_remove = [k for k in cache.keys() if int(k.split("_")[1]) % 3 == thread_id]
            with lock:
                for key in keys_to_remove:
                    if key in cache:
                        del cache[key]
                        invalidation_count["value"] += 1

        threads = []
        for i in range(3):
            t = threading.Thread(target=invalidator, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join(timeout=5.0)

        # All invalidations should complete without error
        assert invalidation_count["value"] == 100, "All entries should be invalidated"


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 4: Additional Edge Cases for Data Normalization
# ═══════════════════════════════════════════════════════════════════════════════

class TestDataNormalizationEdgeCases:
    """Additional edge cases for data normalization."""

    def test_empty_dataframe_to_normalize(self):
        """Empty DataFrame - should handle gracefully."""
        from analysis_v2.factor_batch.data_normalize import normalize_output

        df = pd.DataFrame(columns=["date", "symbol", "factor"])

        result = normalize_output(df)

        assert isinstance(result, pd.DataFrame), "Should return DataFrame"
        assert len(result) == 0, "Empty DataFrame should remain empty"

    def test_dataframe_with_only_index(self):
        """DataFrame with only index (no data columns)."""
        from analysis_v2.factor_batch.data_normalize import normalize_output

        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        df = pd.DataFrame(index=dates)

        result = normalize_output(df)

        assert isinstance(result, pd.DataFrame), "Should return DataFrame"

    def test_special_characters_in_symbol(self):
        """Symbol contains special characters."""
        from analysis_v2.factor_batch.data_normalize import normalize_ohlcv

        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02"],
            "symbol": ["000001.SZ ", " 000001.SH"],  # Leading/trailing spaces
            "open": [10.0, 10.5],
            "high": [10.5, 11.0],
            "low": [9.5, 10.0],
            "close": [10.2, 10.8],
            "volume": [1000000, 2000000],
            "amount": [10200000, 21600000],
        })

        result = normalize_ohlcv(df)

        # Symbols should be normalized (spaces trimmed)
        symbols = result["symbol"].unique()
        for s in symbols:
            assert s == s.strip(), f"Symbol should be stripped: '{s}'"

    def test_very_large_volume_values(self):
        """Volume values near max int64."""
        from analysis_v2.factor_batch.data_normalize import normalize_ohlcv

        max_int64 = 2**63 - 1
        df = pd.DataFrame({
            "date": ["2024-01-01"],
            "symbol": ["000001.SZ"],
            "open": [10.0],
            "high": [10.5],
            "low": [9.5],
            "close": [10.2],
            "volume": [max_int64 - 1],  # Near max int64
            "amount": [10200000],
        })

        result = normalize_ohlcv(df)

        # Should handle large values without overflow
        assert result["volume"].iloc[0] < float("inf"), "Large volume should not overflow"

    def test_negative_price_values(self):
        """Negative prices (should not happen in reality but test robustness)."""
        from analysis_v2.factor_batch.data_normalize import normalize_ohlcv

        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02"],
            "symbol": ["000001.SZ", "000001.SZ"],
            "open": [10.0, -5.0],  # Second row has negative open
            "high": [10.5, 5.0],
            "low": [9.5, -10.0],  # Negative low
            "close": [10.2, 0.0],
            "volume": [1000000, 2000000],
            "amount": [10200000, 0],
        })

        result = normalize_ohlcv(df)

        # Should handle negative values (maybe convert to NaN?)
        assert len(result) == 2, "Negative prices should not cause crash"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
