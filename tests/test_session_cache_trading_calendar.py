"""Test SessionDataSource.get_trading_calendar cache behavior.

Verifies that the lazy-loaded trading calendar:
1. Only calls base DS once (cache hit on subsequent calls).
2. Returns no WARNING log after first call.
3. Correctly slices by start_date, end_date, and count.
"""

from __future__ import annotations

import contextlib
import logging
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from analysis_v2.data.session_cache import SessionDataSource


# Fixture: a realistic trading calendar with weekdays only (Mon-Fri)
@pytest.fixture
def trading_cal() -> pd.DatetimeIndex:
    return pd.bdate_range("2026-01-01", "2026-05-21")


# Fixture: mock base DS that returns trading_cal
@pytest.fixture
def mock_base_ds(trading_cal):
    ds = MagicMock()
    ds.get_trading_calendar.return_value = trading_cal
    return ds


# Fixture: SessionDataSource with heavy init bypassed
@pytest.fixture
def session_ds(mock_base_ds, trading_cal):
    """Construct a SessionDataSource with all preloading skipped.

    We patch every heavy __init__ step so we can test get_trading_calendar
    in isolation without DuckDB / parquet dependencies.
    """
    patches = [
        "analysis_v2.data.session_cache.SessionDataSource._preload_daily",
        "analysis_v2.data.session_cache.SessionDataSource._preload_valuation",
        "analysis_v2.data.session_cache.SessionDataSource._preload_index_daily",
        "analysis_v2.data.session_cache.SessionDataSource._preload_raw_data",
        "analysis_v2.data.session_cache.SessionDataSource._preload_macro_data",
        "analysis_v2.data.session_cache.SessionDataSource._pre_normalize_financial",
        # Also stub DuckDB to avoid real connections
        "analysis_v2.data.session_cache.DuckDBEngine",
        "analysis_v2.data.session_cache._clear_fin_cache",
    ]
    with contextlib.ExitStack() as stack:
        for target in patches:
            stack.enter_context(patch(target))
        ds = SessionDataSource(
            mock_base_ds,
            symbols=["000001.sz"],
            end_date="2026-05-21",
        )
        # Manually set what init would normally compute
        ds._raw_method_map = {}
        yield ds


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_first_call_loads_from_base_ds(session_ds, mock_base_ds, trading_cal):
    """First call should hit base DS and cache the result."""
    result = session_ds.get_trading_calendar()
    assert len(result) == len(trading_cal)
    mock_base_ds.get_trading_calendar.assert_called_once()


def test_second_call_hits_cache(session_ds, mock_base_ds):
    """Second call should NOT hit base DS — cache is warm."""
    session_ds.get_trading_calendar()
    session_ds.get_trading_calendar()
    # Base DS should have been called exactly once (during first call)
    assert mock_base_ds.get_trading_calendar.call_count == 1


def test_many_calls_all_from_cache(session_ds, mock_base_ds):
    """50 calls should all hit cache — base DS called exactly once."""
    for _ in range(50):
        session_ds.get_trading_calendar()
    assert mock_base_ds.get_trading_calendar.call_count == 1


def test_no_warning_emitted(session_ds, caplog):
    """No WARNING log should be emitted, since __getattr__ is bypassed."""
    caplog.set_level(logging.WARNING)
    session_ds.get_trading_calendar()
    session_ds.get_trading_calendar()
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 0, (
        f"Expected 0 warnings, got {len(warnings)}: "
        f"{[r.getMessage() for r in warnings]}"
    )


def test_slice_by_start_date(session_ds, trading_cal):
    """start_date should filter the calendar correctly."""
    result = session_ds.get_trading_calendar(start_date="2026-05-01")
    expected = trading_cal[trading_cal >= pd.Timestamp("2026-05-01")]
    pd.testing.assert_index_equal(result, expected)


def test_slice_by_end_date(session_ds, trading_cal):
    """end_date should filter the calendar correctly."""
    result = session_ds.get_trading_calendar(end_date="2026-01-15")
    expected = trading_cal[trading_cal <= pd.Timestamp("2026-01-15")]
    pd.testing.assert_index_equal(result, expected)


def test_slice_by_both_dates(session_ds, trading_cal):
    """Both start_date and end_date should filter correctly."""
    result = session_ds.get_trading_calendar(
        start_date="2026-03-01", end_date="2026-03-15"
    )
    mask = (trading_cal >= pd.Timestamp("2026-03-01")) & (
        trading_cal <= pd.Timestamp("2026-03-15")
    )
    expected = trading_cal[mask]
    pd.testing.assert_index_equal(result, expected)


def test_count_returns_last_n(session_ds, trading_cal):
    """count should return the last N trading days."""
    result = session_ds.get_trading_calendar(count=5)
    expected = trading_cal[-5:]
    pd.testing.assert_index_equal(result, expected)


def test_count_with_end_date(session_ds, trading_cal):
    """count + end_date should return last N days before end_date."""
    result = session_ds.get_trading_calendar(end_date="2026-03-15", count=3)
    mask = trading_cal <= pd.Timestamp("2026-03-15")
    expected = trading_cal[mask][-3:]
    pd.testing.assert_index_equal(result, expected)


def test_cached_full_calendar_not_mutated_by_slicing(session_ds, trading_cal):
    """Slicing should not mutate the cached full calendar."""
    session_ds.get_trading_calendar(start_date="2026-05-01")
    # Internal cache should still be the full calendar
    assert len(session_ds._trading_calendar) == len(trading_cal)


def test_method_is_on_class_not_getattr(session_ds):
    """get_trading_calendar must be a direct method, not delegated via __getattr__."""
    assert "get_trading_calendar" in type(session_ds).__dict__


def test_call_count_parameter_forward(session_ds, mock_base_ds):
    """count parameter works correctly — base DS should NOT be called with count."""
    session_ds.get_trading_calendar(count=5)
    # Base DS was called with no args (returns full calendar); slicing is local
    mock_base_ds.get_trading_calendar.assert_called_once_with()
