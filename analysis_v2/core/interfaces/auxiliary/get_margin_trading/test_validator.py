"""pytest tests for get_margin_trading validator."""

import pytest
import pandas as pd
import numpy as np

from .validator import (
    validate_symbol,
    validate_date,
    validate_date_range,
    validate_return_type,
    validate_required_columns,
    validate_index_is_datetime,
    validate_get_margin_trading_params,
    validate_get_margin_trading_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    MarginTradingValidationError,
    StockCodeFormatError,
    DateFormatError,
    DateRangeError,
    ReturnTypeError,
    RequiredColumnsError,
    REQUIRED_COLUMNS,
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

    def test_validate_return_type_valid_dataframe(self):
        """Test valid DataFrame return type."""
        df = pd.DataFrame({"margin_balance": [1000.0], "margin_buy": [500.0]})
        result = validate_return_type(df)
        assert isinstance(result, pd.DataFrame)

    @pytest.mark.parametrize("result", [
        None,
        "not a dataframe",
        [1, 2, 3],
        {"margin_balance": 1000.0},
        123,
    ])
    def test_validate_return_type_invalid(self, result):
        """Test invalid return types."""
        with pytest.raises(ReturnTypeError):
            validate_return_type(result)


class TestRequiredColumnsValidation:
    """Test required columns validation."""

    def test_validate_required_columns_valid(self):
        """Test required columns validation with valid data."""
        df = pd.DataFrame({
            "margin_balance": [1000.0],
            "margin_buy": [500.0],
            "margin_repay": [100.0],
            "short_balance": [300.0],
            "short_sell": [200.0],
        })
        validate_required_columns(df)

    def test_validate_required_columns_missing(self):
        """Test required columns validation with missing columns."""
        df = pd.DataFrame({
            "margin_balance": [1000.0],
            "margin_buy": [500.0],
        })
        with pytest.raises(RequiredColumnsError):
            validate_required_columns(df)

    def test_validate_required_columns_empty_dataframe(self):
        """Test required columns validation with empty DataFrame."""
        df = pd.DataFrame()
        validate_required_columns(df)


class TestIndexValidation:
    """Test index validation functions."""

    def test_validate_index_is_datetime_valid(self):
        """Test datetime index validation with valid index."""
        df = pd.DataFrame(
            {"margin_balance": [1000.0, 1100.0]},
            index=pd.to_datetime(["2024-01-01", "2024-01-02"])
        )
        validate_index_is_datetime(df)

    def test_validate_index_is_datetime_invalid(self):
        """Test datetime index validation with invalid index."""
        df = pd.DataFrame({"margin_balance": [1000.0, 1100.0]}, index=[1, 2])
        with pytest.raises(ReturnTypeError):
            validate_index_is_datetime(df)

    def test_validate_index_is_datetime_empty(self):
        """Test datetime index validation with empty DataFrame."""
        df = pd.DataFrame()
        validate_index_is_datetime(df)


class TestParameterValidation:
    """Test parameter validation functions."""

    def test_validate_get_margin_trading_params_full(self):
        """Test full parameter validation."""
        result = validate_get_margin_trading_params(
            symbol="000001.XSHE",
            start_date="2024-01-01",
            end_date="2024-12-31"
        )
        assert result["symbol"] == "000001"
        assert result["start_date"] == "2024-01-01"
        assert result["end_date"] == "2024-12-31"

    def test_validate_get_margin_trading_params_no_dates(self):
        """Test parameter validation without dates."""
        result = validate_get_margin_trading_params(symbol="600000")
        assert result["symbol"] == "600000"
        assert result["start_date"] is None
        assert result["end_date"] is None

    def test_validate_get_margin_trading_params_only_start(self):
        """Test parameter validation with only start_date."""
        result = validate_get_margin_trading_params(
            symbol="000001.XSHE",
            start_date="2024-01-01"
        )
        assert result["symbol"] == "000001"
        assert result["start_date"] == "2024-01-01"
        assert result["end_date"] is None

    def test_validate_get_margin_trading_params_invalid_range(self):
        """Test parameter validation with invalid date range."""
        with pytest.raises(DateRangeError):
            validate_get_margin_trading_params(
                symbol="000001.XSHE",
                start_date="2024-12-31",
                end_date="2024-01-01"
            )


class TestResultValidation:
    """Test result validation functions."""

    def test_validate_get_margin_trading_result_valid(self):
        """Test valid result validation."""
        df = pd.DataFrame({
            "margin_balance": [1000.0, 1100.0],
            "margin_buy": [500.0, 600.0],
            "margin_repay": [100.0, 150.0],
            "short_balance": [300.0, 350.0],
            "short_sell": [200.0, 250.0],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))

        result = validate_get_margin_trading_result(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2

    def test_validate_get_margin_trading_result_empty(self):
        """Test result validation with empty DataFrame."""
        df = pd.DataFrame()
        result = validate_get_margin_trading_result(df)
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_validate_get_margin_trading_result_missing_columns(self):
        """Test result validation with missing columns."""
        df = pd.DataFrame({
            "margin_balance": [1000.0],
        }, index=pd.to_datetime(["2024-01-01"]))
        with pytest.raises(RequiredColumnsError):
            validate_get_margin_trading_result(df)

    def test_validate_get_margin_trading_result_wrong_index(self):
        """Test result validation with wrong index type."""
        df = pd.DataFrame({
            "margin_balance": [1000.0],
            "margin_buy": [500.0],
            "margin_repay": [100.0],
            "short_balance": [300.0],
            "short_sell": [200.0],
        }, index=[1])
        with pytest.raises(ReturnTypeError):
            validate_get_margin_trading_result(df)


class TestFullValidation:
    """Test full validation functions."""

    def test_validate_params_and_result_full(self):
        """Test combined parameter and result validation."""
        params = {
            "symbol": "000001.XSHE",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
        }
        df = pd.DataFrame({
            "margin_balance": [1000.0, 1100.0],
            "margin_buy": [500.0, 600.0],
            "margin_repay": [100.0, 150.0],
            "short_balance": [300.0, 350.0],
            "short_sell": [200.0, 250.0],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))

        validate_params_and_result(params, df)

    def test_validate_params_alias(self):
        """Test validate_params alias function."""
        params = {
            "symbol": "000001.XSHE",
            "start_date": "2024-01-01",
        }
        result = validate_params(params)
        assert result["symbol"] == "000001"

    def test_validate_result_alias(self):
        """Test validate_result alias function."""
        df = pd.DataFrame({
            "margin_balance": [1000.0],
            "margin_buy": [500.0],
            "margin_repay": [100.0],
            "short_balance": [300.0],
            "short_sell": [200.0],
        }, index=pd.to_datetime(["2024-01-01"]))
        result = validate_result(df)
        assert isinstance(result, pd.DataFrame)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])