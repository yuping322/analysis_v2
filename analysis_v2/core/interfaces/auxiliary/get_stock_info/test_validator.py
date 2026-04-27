"""pytest tests for get_stock_info validator."""

import pytest

from .validator import (
    validate_symbol,
    validate_return_type,
    validate_required_keys,
    validate_get_stock_info_params,
    validate_get_stock_info_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    StockInfoValidationError,
    MissingKeyError,
    StockCodeFormatError,
    ReturnTypeError,
    REQUIRED_KEYS,
    OPTIONAL_KEYS,
)


class TestStockCodeFormatValidation:
    """Test stock code format validation."""

    @pytest.mark.parametrize("symbol,expected", [
        ("000001", "000001"),
        ("600000", "600000"),
        ("000001.XSHE", "000001"),
        ("600000.SH", "600000"),
        ("000001.XSHG", "000001"),
        ("600000.XSHE", "600000"),
        ("000001.SH", "000001"),
        ("000001.SZ", "000001"),
    ])
    def test_valid_symbol_formats(self, symbol, expected):
        """Test various valid stock symbol formats."""
        result = validate_symbol(symbol)
        assert result == expected

    @pytest.mark.parametrize("symbol", [
        "",
        "   ",
        None,
        "ABCDEF",
        "00001",
        "0000001",
        "000001.XHK",
        "000001.XSHEX",
    ])
    def test_invalid_symbol_formats(self, symbol):
        """Test various invalid stock symbol formats."""
        with pytest.raises((StockCodeFormatError, TypeError)):
            validate_symbol(symbol)


class TestReturnTypeValidation:
    """Test return type validation."""

    def test_validate_return_type_valid_dict(self):
        """Test valid dict return type."""
        d = {"name": "test", "industry": "test", "list_date": "2024-01-01"}
        result = validate_return_type(d)
        assert isinstance(result, dict)
        assert len(result) == 3

    @pytest.mark.parametrize("result", [
        None,
        "not a dict",
        [1, 2, 3],
        {"key": "value"},
        "string",
        123,
    ])
    def test_validate_return_type_invalid(self, result):
        """Test invalid return types."""
        with pytest.raises(ReturnTypeError):
            validate_return_type(result)


class TestRequiredKeysValidation:
    """Test required keys validation."""

    def test_validate_required_keys_valid(self):
        """Test required keys validation with valid data."""
        d = {
            "name": "平安银行",
            "industry": "银行",
            "list_date": "1991-04-03",
        }
        validate_required_keys(d)

    def test_validate_required_keys_all_present(self):
        """Test required keys validation with all keys present."""
        d = {
            "name": "平安银行",
            "industry": "银行",
            "list_date": "1991-04-03",
            "delist_date": None,
            "special_name": "平安银行",
        }
        validate_required_keys(d)

    def test_validate_required_keys_missing(self):
        """Test required keys validation with missing keys."""
        d = {"name": "平安银行"}
        with pytest.raises(MissingKeyError):
            validate_required_keys(d)

    def test_validate_required_keys_multiple_missing(self):
        """Test required keys validation with multiple missing keys."""
        d = {}
        with pytest.raises(MissingKeyError):
            validate_required_keys(d)


class TestParameterValidation:
    """Test parameter validation functions."""

    def test_validate_get_stock_info_params_full(self):
        """Test full parameter validation."""
        result = validate_get_stock_info_params(symbol="000001.XSHE")
        assert result["symbol"] == "000001"

    def test_validate_get_stock_info_params_simple(self):
        """Test parameter validation with simple symbol."""
        result = validate_get_stock_info_params(symbol="600000")
        assert result["symbol"] == "600000"

    def test_validate_get_stock_info_params_invalid(self):
        """Test parameter validation with invalid symbol."""
        with pytest.raises(StockCodeFormatError):
            validate_get_stock_info_params(symbol="invalid")


class TestResultValidation:
    """Test result validation functions."""

    def test_validate_get_stock_info_result_valid(self):
        """Test valid result validation."""
        d = {
            "name": "平安银行",
            "industry": "银行",
            "list_date": "1991-04-03",
        }
        result = validate_get_stock_info_result(d)
        assert isinstance(result, dict)
        assert result["name"] == "平安银行"

    def test_validate_get_stock_info_result_with_optional(self):
        """Test result validation with optional keys."""
        d = {
            "name": "平安银行",
            "industry": "银行",
            "list_date": "1991-04-03",
            "delist_date": None,
            "special_name": "平安银行",
        }
        result = validate_get_stock_info_result(d)
        assert isinstance(result, dict)
        assert "delist_date" in result
        assert "special_name" in result

    def test_validate_get_stock_info_result_missing_required(self):
        """Test result validation with missing required keys."""
        d = {"name": "平安银行"}
        with pytest.raises(MissingKeyError):
            validate_get_stock_info_result(d)

    def test_validate_get_stock_info_result_wrong_type(self):
        """Test result validation with wrong type."""
        with pytest.raises(ReturnTypeError):
            validate_get_stock_info_result("not a dict")


class TestFullValidation:
    """Test full validation functions."""

    def test_validate_params_and_result_full(self):
        """Test combined parameter and result validation."""
        params = {"symbol": "000001.XSHE"}
        result = {
            "name": "平安银行",
            "industry": "银行",
            "list_date": "1991-04-03",
        }

        validate_params_and_result(params, result)

    def test_validate_params_alias(self):
        """Test validate_params alias function."""
        params = {"symbol": "000001.XSHE"}
        result = validate_params(params)
        assert result["symbol"] == "000001"

    def test_validate_result_alias(self):
        """Test validate_result alias function."""
        d = {
            "name": "平安银行",
            "industry": "银行",
            "list_date": "1991-04-03",
        }
        result = validate_result(d)
        assert isinstance(result, dict)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])