"""Test SessionDataSource lazy-load thread safety.

Verifies that _batch_lock double-check prevents duplicate DuckDB queries
when multiple threads simultaneously trigger lazy-load for the same symbol.
"""

from __future__ import annotations

import contextlib
import threading
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from analysis_v2.data.session_cache import SessionDataSource


@pytest.fixture
def mock_base_ds():
    return MagicMock()


_SAMPLE_DAILY = pd.DataFrame(
    {
        "symbol": ["000001.sz"],
        "date": ["2024-01-02"],
        "open": [10.0],
        "high": [11.0],
        "low": [9.0],
        "close": [10.5],
        "volume": [1_000_000],
        "amount": [10_000_000],
        "turnover_rate": [0.01],
        "adjust": ["qfq"],
    }
)

_SAMPLE_VALUATION = pd.DataFrame(
    {
        "symbol": ["000001.sz"],
        "date": ["2024-01-02"],
        "pe_ratio": [15.0],
        "pb_ratio": [1.5],
        "ps_ratio": [2.0],
        "pcf_ratio": [10.0],
        "market_cap": [1e9],
        "circulating_market_cap": [8e8],
    }
)

_SAMPLE_INDEX = pd.DataFrame(
    {
        "index_code": ["000300.sh"],
        "date": ["2024-01-02"],
        "close": [3500.0],
    }
)


def _build_session(mock_base_ds, symbols, patches_extra=None):
    """Build a SessionDataSource with all preloading skipped."""
    patches = [
        "analysis_v2.data.session_cache.SessionDataSource._preload_daily",
        "analysis_v2.data.session_cache.SessionDataSource._preload_valuation",
        "analysis_v2.data.session_cache.SessionDataSource._preload_index_daily",
        "analysis_v2.data.session_cache.SessionDataSource._preload_raw_data",
        "analysis_v2.data.session_cache.SessionDataSource._preload_macro_data",
        "analysis_v2.data.session_cache.SessionDataSource._pre_normalize_financial",
        "analysis_v2.data.session_cache.DuckDBEngine",
        "analysis_v2.data.session_cache._clear_fin_cache",
    ]
    if patches_extra:
        patches.extend(patches_extra)

    with contextlib.ExitStack() as stack:
        for target in patches:
            stack.enter_context(patch(target))
        ds = SessionDataSource(
            mock_base_ds,
            symbols=symbols,
            end_date="2024-06-01",
        )
        ds._raw_method_map = {}
    return ds


class TestLazyLoadDailyThreadSafety:
    """_reload_daily_for_symbol — concurrent threads must not duplicate DuckDB."""

    def test_concurrent_miss_duplicates_suppressed(self):
        """5 threads miss cache → _load_daily_fallback called exactly once."""
        ds = _build_session(MagicMock(), symbols=["000001.sz"])

        with patch.object(
            ds, "_load_daily_fallback", return_value=_SAMPLE_DAILY
        ) as mock_load:
            errors = []
            n_threads = 5
            barrier = threading.Barrier(n_threads, timeout=5)

            def worker():
                barrier.wait()
                try:
                    result = ds.get_stock_daily("000001.sz")
                    assert isinstance(result, pd.DataFrame)
                except Exception as e:
                    errors.append(e)

            threads = [threading.Thread(target=worker) for _ in range(n_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert len(errors) == 0, f"Errors: {errors[:5]}"
            assert mock_load.call_count == 1, (
                f"_load_daily_fallback called {mock_load.call_count} times, expected 1"
            )

    def test_subsequent_calls_hit_cache(self):
        """After one thread loads, other threads hit cache without DuckDB."""
        ds = _build_session(MagicMock(), symbols=["000001.sz"])

        with patch.object(
            ds, "_load_daily_fallback", return_value=_SAMPLE_DAILY
        ) as mock_load:
            # First call — triggers lazy-load
            ds.get_stock_daily("000001.sz")
            assert mock_load.call_count == 1

            # Subsequent calls — all hit cache
            for _ in range(20):
                ds.get_stock_daily("000001.sz")
            assert mock_load.call_count == 1


class TestLazyLoadValuationThreadSafety:
    """_reload_valuation_for_symbol — concurrent threads must not duplicate DuckDB."""

    def test_concurrent_miss_duplicates_suppressed(self):
        ds = _build_session(MagicMock(), symbols=["000001.sz"])

        with patch.object(
            ds._engine, "batch_load", return_value=_SAMPLE_VALUATION
        ) as mock_load:
            errors = []
            n_threads = 5
            barrier = threading.Barrier(n_threads, timeout=5)

            def worker():
                barrier.wait()
                try:
                    result = ds.get_valuation("000001.sz")
                    assert isinstance(result, pd.DataFrame)
                except Exception as e:
                    errors.append(e)

            threads = [threading.Thread(target=worker) for _ in range(n_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert len(errors) == 0, f"Errors: {errors[:5]}"
            assert mock_load.call_count == 1, (
                f"batch_load called {mock_load.call_count} times, expected 1"
            )


class TestLazyLoadIndexDailyThreadSafety:
    """_reload_index_daily — concurrent threads must not duplicate DuckDB."""

    def test_concurrent_miss_duplicates_suppressed(self):
        ds = _build_session(MagicMock(), symbols=["000001.sz"])

        with patch.object(
            ds._engine, "batch_load", return_value=_SAMPLE_INDEX
        ) as mock_load:
            errors = []
            n_threads = 5
            barrier = threading.Barrier(n_threads, timeout=5)

            def worker():
                barrier.wait()
                try:
                    result = ds.get_index_daily("000300.sh")
                    assert isinstance(result, pd.DataFrame)
                except Exception as e:
                    errors.append(e)

            threads = [threading.Thread(target=worker) for _ in range(n_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert len(errors) == 0, f"Errors: {errors[:5]}"
            assert mock_load.call_count == 1, (
                f"batch_load called {mock_load.call_count} times, expected 1"
            )

    def test_subsequent_calls_hit_cache(self):
        ds = _build_session(MagicMock(), symbols=["000001.sz"])

        with patch.object(
            ds._engine, "batch_load", return_value=_SAMPLE_INDEX
        ) as mock_load:
            ds.get_index_daily("000300.sh")
            assert mock_load.call_count == 1

            for _ in range(20):
                ds.get_index_daily("000300.sh")
            assert mock_load.call_count == 1
