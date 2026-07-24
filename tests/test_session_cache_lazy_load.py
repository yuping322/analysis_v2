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


class TestLazyLoadDailyNoLoopOnEmpty:
    """Regression: symbols whose data source returns no rows must not
    trigger lazy-load loops on every call.

    Bug origin (2026-07-24): running ``factor factor-batch`` on
    2026-07-22..2026-07-23 with category ``industry`` entered an
    infinite ``Session cache: lazy-load daily for ... + 11047 others
    (should happen once)`` loop. Each of 5511 symbols took ~11s because
    the empty-data symbols were never recorded as exhausted — every
    subsequent lazy-load kept re-including them in ``uncached``.

    Fix: after a lazy-load completes with no data for a symbol, record
    ``_daily_exhausted[symbol] = end_date`` so batch_pop and the next
    lazy-load skip it.
    """

    def test_empty_symbol_does_not_re_trigger_lazy_load(self):
        """Symbol whose data source returns empty must only lazy-load once."""
        ds = _build_session(
            MagicMock(),
            symbols=["920982.bj", "000001.sz"],  # 北交所空数据 + 一个有数据的
        )

        with patch.object(
            ds,
            "_load_daily_fallback",
            return_value=_SAMPLE_DAILY,  # 只返回 000001.sz 的数据
        ) as mock_load:
            # 首次请求空数据 symbol — 触发 lazy-load
            ds.get_stock_daily("920982.bj")
            assert mock_load.call_count == 1

            # 再次请求同一个空数据 symbol — 不应再触发 lazy-load
            ds.get_stock_daily("920982.bj")
            assert mock_load.call_count == 1, (
                f"empty symbol lazy-loaded {mock_load.call_count} times, "
                "expected 1 — loop regression"
            )

            # 触发 batch_pop 路径 (另一个 symbol row 数不足)
            ds.get_stock_daily("920982.bj", count=10)
            assert mock_load.call_count == 1, (
                "batch_pop re-triggered lazy-load for symbol already known empty"
            )

    def test_exhausted_marker_set_for_empty_symbol(self):
        """Empty symbol gets ``_daily_exhausted[sym] = end_date`` marker."""
        ds = _build_session(
            MagicMock(),
            symbols=["920982.bj", "000001.sz"],
        )

        with patch.object(
            ds,
            "_load_daily_fallback",
            return_value=_SAMPLE_DAILY,
        ):
            ds.get_stock_daily("920982.bj")

        # 920982.bj 应被标记为 exhausted (无数据 marker)
        assert "920982.bj" in ds._daily_exhausted
        # 000001.sz 有数据，应被标记为最早数据点（real earliest）
        assert "000001.sz" in ds._daily_exhausted
        assert ds._daily_exhausted["000001.sz"] == pd.Timestamp("2024-01-02")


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
