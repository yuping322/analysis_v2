"""pytest tests for get_index_components validator."""

import pytest
import pandas as pd

from .validator import (
    validate_index_symbol,
    validate_date,
    validate_return_type,
    validate_get_index_components_params,
    validate_get_index_components_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    IndexComponentsValidationError,
    IndexCodeFormatError,
    DateFormatError,
    ReturnTypeError,
    DATE_PATTERN,
)


class TestIndexCodeFormat:
    """Test index code format validation."""

    @pytest.mark.parametrize("index_symbol,expected", [
        ("000001", "000001"),
        ("399001", "399001"),
        ("000001.XSHE", "000001"),
        ("399001.SH", "399001"),
        ("000001.XSHG", "000001"),
        ("399001.XSHE", "399001"),
        ("000001.SH", "000001"),
        ("399001.SZ", "399001"),
    ])
    def test_valid_index_symbol_formats(self, index_symbol, expected):
        """Test various valid index symbol formats."""
        result = validate_index_symbol(index_symbol)
        assert result == expected

    @pytest.mark.parametrize("index_symbol", [
        "",
        "   ",
        None,
        "ABCDEF",
        "00001",
        "0000001",
        "000001.XHK",
        "000001.XSHEX",
    ])
    def test_invalid_index_symbol_formats(self, index_symbol):
        """Test various invalid index symbol formats."""
        with pytest.raises((IndexCodeFormatError, TypeError)):
            validate_index_symbol(index_symbol)


class TestParameterValidation:
    """Test parameter validation functions."""

    @pytest.mark.parametrize("date_str,expected", [
        ("2024-01-01", "2024-01-01"),
        ("2024-12-31", "2024-12-31"),
        ("2023-06-15", "2023-06-15"),
    ])
    def test_validate_date(self, date_str, expected):
        """Test date validation."""
        result = validate_date(date_str, "date")
        assert result == expected

    @pytest.mark.parametrize("date_str", [
        None,
        "",
        "   ",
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
            validate_date(date_str, "date")


class TestReturnValidation:
    """Test return value validation."""

    @pytest.mark.parametrize("result", [
        ["000001", "600000"],
        ["000001"],
        [],
    ])
    def test_validate_return_type_valid(self, result):
        """Test valid list return types."""
        validated = validate_return_type(result)
        assert isinstance(validated, list)
        assert validated == result

    @pytest.mark.parametrize("result", [
        None,
        "not a list",
        {"000001", "600000"},
        {"000001": "name"},
        123,
    ])
    def test_validate_return_type_invalid(self, result):
        """Test invalid return types."""
        with pytest.raises(ReturnTypeError):
            validate_return_type(result)

    def test_validate_return_type_list_with_non_string(self):
        """Test list containing non-string items."""
        result = ["000001", 600000, "000002"]
        with pytest.raises(ReturnTypeError):
            validate_return_type(result)


class TestFullValidation:
    """Test full validation functions."""

    def test_validate_get_index_components_params_full(self):
        """Test full parameter validation."""
        result = validate_get_index_components_params(
            index_symbol="000001",
            date="2024-01-01",
        )
        assert result["index_symbol"] == "000001"
        assert result["date"] == "2024-01-01"

    def test_validate_get_index_components_params_with_suffix(self):
        """Test parameter validation with exchange suffix."""
        result = validate_get_index_components_params(
            index_symbol="000001.SH",
            date="2024-12-31",
        )
        assert result["index_symbol"] == "000001"
        assert result["date"] == "2024-12-31"

    def test_validate_get_index_components_result_full(self):
        """Test full result validation."""
        result = validate_get_index_components_result(
            ["000001", "600000", "000002"]
        )
        assert isinstance(result, list)
        assert len(result) == 3
        assert result == ["000001", "600000", "000002"]

    def test_validate_get_index_components_result_empty(self):
        """Test result validation with empty list."""
        result = validate_get_index_components_result([])
        assert result == []

    def test_validate_params_and_result_full(self):
        """Test combined parameter and result validation."""
        params = {
            "index_symbol": "000001",
            "date": "2024-01-01",
        }
        result_list = ["000001", "600000"]

        validate_params_and_result(params, result_list)

    def test_validate_params_alias(self):
        """Test validate_params alias function."""
        params = {
            "index_symbol": "399001",
            "date": "2024-06-15",
        }
        result = validate_params(params)
        assert result["index_symbol"] == "399001"
        assert result["date"] == "2024-06-15"

    def test_validate_result_alias(self):
        """Test validate_result alias function."""
        result_list = ["000001", "600000"]
        result = validate_result(result_list)
        assert result == result_list


if __name__ == "__main__":
    pytest.main([__file__, "-v"])