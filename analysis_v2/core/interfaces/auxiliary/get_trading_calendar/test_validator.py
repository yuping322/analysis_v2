"""pytest tests for get_trading_calendar validator."""

import pytest
import pandas as pd

from .validator import (
    validate_date,
    validate_date_range,
    validate_return_type,
    validate_get_trading_calendar_params,
    validate_get_trading_calendar_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    TradingCalendarValidationError,
    DateFormatError,
    DateRangeError,
    ReturnTypeError,
    DATE_PATTERN,
)


class TestDateValidation:
    """Test date validation functions."""

    @pytest.mark.parametrize("date_str,expected", [
        ("2024-01-01", "2024-01-01"),
        ("2024-12-31", "2024-12-31"),
        ("2023-06-15", "2023-06-15"),
        (None, None),
        ("", None),
        ("  ", None),
    ])
    def test_validate_date(self, date_str, expected):
        """Test date validation."""
        result = validate_date(date_str, "test_date")
        assert result == expected

    @pytest.mark.parametrize("date_str", [
        "2024-13-01",
        "2024-00-15",
        "2024-01-32",
        "2024-01-00",
        "24-01-01",
        "2024/01/01",
        "01-01-2024",
        "2024-1-1",
    ])
    def test_invalid_date_formats(self, date_str):
        """Test invalid date formats."""
        with pytest.raises(DateFormatError):
            validate_date(date_str, "test_date")


class TestDateRangeValidation:
    """Test date range validation."""

    def test_validate_date_range_valid(self):
        """Test valid date range."""
        validate_date_range("2024-01-01", "2024-12-31")

    def test_validate_date_range_invalid(self):
        """Test invalid date range (start > end)."""
        with pytest.raises(DateRangeError):
            validate_date_range("2024-12-31", "2024-01-01")

    def test_validate_date_range_same_date(self):
        """Test same start and end date."""
        validate_date_range("2024-06-15", "2024-06-15")

    @pytest.mark.parametrize("start_date,end_date", [
        (None, "2024-12-31"),
        ("2024-01-01", None),
        (None, None),
    ])
    def test_validate_date_range_with_none(self, start_date, end_date):
        """Test date range with None values."""
        validate_date_range(start_date, end_date)


class TestReturnTypeValidation:
    """Test return type validation."""

    def test_validate_return_type_valid_datetimeindex(self):
        """Test valid DatetimeIndex return type."""
        idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
        result = validate_return_type(idx)
        assert isinstance(result, pd.DatetimeIndex)
        assert len(result) == 3

    @pytest.mark.parametrize("result", [
        None,
        "not a datetimeindex",
        [1, 2, 3],
        {"2024-01-01"},
        pd.DataFrame(),
    ])
    def test_validate_return_type_invalid(self, result):
        """Test invalid return types."""
        with pytest.raises(ReturnTypeError):
            validate_return_type(result)


class TestParameterValidation:
    """Test parameter validation functions."""

    def test_validate_get_trading_calendar_params_full(self):
        """Test full parameter validation."""
        result = validate_get_trading_calendar_params(
            start_date="2024-01-01",
            end_date="2024-12-31"
        )
        assert result["start_date"] == "2024-01-01"
        assert result["end_date"] == "2024-12-31"

    def test_validate_get_trading_calendar_params_no_dates(self):
        """Test parameter validation without dates."""
        result = validate_get_trading_calendar_params()
        assert result["start_date"] is None
        assert result["end_date"] is None

    def test_validate_get_trading_calendar_params_only_start(self):
        """Test parameter validation with only start_date."""
        result = validate_get_trading_calendar_params(start_date="2024-01-01")
        assert result["start_date"] == "2024-01-01"
        assert result["end_date"] is None

    def test_validate_get_trading_calendar_params_only_end(self):
        """Test parameter validation with only end_date."""
        result = validate_get_trading_calendar_params(end_date="2024-12-31")
        assert result["start_date"] is None
        assert result["end_date"] == "2024-12-31"

    def test_validate_get_trading_calendar_params_invalid_range(self):
        """Test parameter validation with invalid date range."""
        with pytest.raises(DateRangeError):
            validate_get_trading_calendar_params(
                start_date="2024-12-31",
                end_date="2024-01-01"
            )


class TestResultValidation:
    """Test result validation functions."""

    def test_validate_get_trading_calendar_result_valid(self):
        """Test valid result validation."""
        idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
        result = validate_get_trading_calendar_result(idx)
        assert isinstance(result, pd.DatetimeIndex)
        assert len(result) == 3

    def test_validate_get_trading_calendar_result_empty(self):
        """Test result validation with empty index."""
        idx = pd.to_datetime([])
        result = validate_get_trading_calendar_result(idx)
        assert isinstance(result, pd.DatetimeIndex)
        assert len(result) == 0


class TestFullValidation:
    """Test full validation functions."""

    def test_validate_params_and_result_full(self):
        """Test combined parameter and result validation."""
        params = {
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
        }
        idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])

        validate_params_and_result(params, idx)

    def test_validate_params_alias(self):
        """Test validate_params alias function."""
        params = {
            "start_date": "2024-01-01",
            "end_date": "2024-01-03",
        }
        result = validate_params(params)
        assert result["start_date"] == "2024-01-01"

    def test_validate_result_alias(self):
        """Test validate_result alias function."""
        idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        result = validate_result(idx)
        assert isinstance(result, pd.DatetimeIndex)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])