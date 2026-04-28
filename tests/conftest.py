"""Conftest for edge case tests — mocks missing optional dependencies and provides test utilities."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from typing import Optional, Union, Tuple

import pandas as pd
import pytest


class _FakeModule:
    """Lazy fake module for missing optional dependencies."""

    def __getattr__(self, name: str):
        if name == "njit":
            return lambda x=None: (lambda f: f if x is None else x)
        return _FakeModule()

    def __call__(self, *args, **kwargs):
        return _FakeModule()


for _mod in [
    "akshare", "duckdb", "numba", "tushare", "baostock",
]:
    if _mod not in sys.modules:
        sys.modules[_mod] = _FakeModule()
        sys.modules[f"{_mod}.stats"] = _FakeModule()
        sys.modules[f"{_mod}.linear_model"] = _FakeModule()
        sys.modules[f"{_mod}.ta"] = _FakeModule()


def _get_mock_data_source():
    """Lazily import and return MockDataSource to avoid import chain issues."""
    from analysis_v2.data.mock_adapter import MockDataSource
    return MockDataSource(seed=42)


def get_valid_trading_date(days_back: int = 5) -> str:
    """Get a valid trading date (not a weekend or holiday).

    Args:
        days_back: Number of business days to go back from today

    Returns:
        A valid trading date string in 'YYYY-MM-DD' format
    """
    mock_ds = _get_mock_data_source()
    today = datetime.now()
    start = (today - timedelta(days=30)).strftime("%Y-%m-%d")
    end = today.strftime("%Y-%m-%d")

    calendar = mock_ds.get_trading_calendar(start_date=start, end_date=end)
    if len(calendar) == 0:
        return "2026-04-25"

    recent_dates = sorted(calendar)[-days_back:]
    return recent_dates[-1].strftime("%Y-%m-%d")


def get_trading_date_range(start_days_back: int = 20, end_days_back: int = 5) -> Tuple[str, str]:
    """Get a valid trading date range.

    Args:
        start_days_back: Number of business days back for start date
        end_days_back: Number of business days back for end date

    Returns:
        Tuple of (start_date, end_date) strings
    """
    mock_ds = _get_mock_data_source()
    today = datetime.now()
    start = (today - timedelta(days=60)).strftime("%Y-%m-%d")
    end = today.strftime("%Y-%m-%d")

    calendar = mock_ds.get_trading_calendar(start_date=start, end_date=end)
    if len(calendar) == 0:
        return ("2026-04-01", "2026-04-25")

    sorted_dates = sorted(calendar)
    start_date = sorted_dates[-start_days_back].strftime("%Y-%m-%d")
    end_date = sorted_dates[-end_days_back].strftime("%Y-%m-%d")
    return start_date, end_date


class EmptyDataResult:
    """Result wrapper that distinguishes truly empty data from errors.

    Attributes:
        is_empty: True if the result contains no data
        is_error: True if the empty result was caused by an exception
        error_message: Description of the error if is_error is True
        raw_result: The original data result
    """
    def __init__(
        self,
        raw_result: Union[pd.DataFrame, list, dict, None],
        is_error: bool = False,
        error_message: Optional[str] = None
    ):
        self.raw_result = raw_result
        self.is_error = is_error
        self.error_message = error_message

        if raw_result is None:
            self.is_empty = True
        elif isinstance(raw_result, pd.DataFrame):
            self.is_empty = raw_result.empty
        elif isinstance(raw_result, (list, dict)):
            self.is_empty = len(raw_result) == 0
        else:
            self.is_empty = False

    @property
    def is_truly_empty(self) -> bool:
        """Returns True only if data is legitimately empty (no error)."""
        return self.is_empty and not self.is_error

    @property
    def is_empty_due_to_error(self) -> bool:
        """Returns True if empty result was caused by an exception."""
        return self.is_empty and self.is_error

    def __repr__(self):
        if self.is_error:
            return f"EmptyDataResult(error={self.error_message!r})"
        elif self.is_empty:
            return "EmptyDataResult(truly_empty=True)"
        return f"EmptyDataResult(has_data=True)"


def safe_call_data_source(ds, method_name: str, **kwargs) -> EmptyDataResult:
    """Safely call a data source method and distinguish errors from empty data.

    Args:
        ds: Data source instance
        method_name: Name of the method to call
        **kwargs: Arguments to pass to the method

    Returns:
        EmptyDataResult wrapping the call result
    """
    method = getattr(ds, method_name, None)
    if method is None:
        return EmptyDataResult(
            raw_result=None,
            is_error=True,
            error_message=f"Method {method_name} not found"
        )

    try:
        result = method(**kwargs)
        return EmptyDataResult(raw_result=result)
    except Exception as e:
        return EmptyDataResult(
            raw_result=None,
            is_error=True,
            error_message=str(e)
        )


@pytest.fixture
def valid_trading_date():
    """Fixture providing a single valid trading date."""
    return get_valid_trading_date()


@pytest.fixture
def trading_date_range():
    """Fixture providing a valid (start_date, end_date) tuple."""
    return get_trading_date_range()


@pytest.fixture
def mock_data_source():
    """Fixture providing a MockDataSource instance."""
    from analysis_v2.data.mock_adapter import MockDataSource
    return MockDataSource(seed=42)
