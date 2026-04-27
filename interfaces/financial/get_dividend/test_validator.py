"""pytest tests for get_dividend validator."""

import pytest
import pandas as pd
import numpy as np

from .validator import (
    validate_symbol,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_get_dividend_params,
    validate_get_dividend_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    GetDividendValidationError,
    StockCodeFormatError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    REQUIRED_COLUMNS,
)


class TestStockCodeFormat:
    """Test stock code format validation."""

    @pytest.mark.parametrize("symbol,expected", [
        ("000001", "000001"),
        ("600000", "600000"),
        ("000001.XSHE", "000001"),
        ("600000.SH", "600000"),
        ("000001.XSHG", "000001"),
        ("600000.XSHE", "600000"),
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
    ])
    def test_invalid_symbol_formats(self, symbol):
        """Test various invalid stock symbol formats."""
        with pytest.raises((StockCodeFormatError, TypeError)):
            validate_symbol(symbol)


class TestReturnValidation:
    """Test return value validation."""

    def test_validate_return_type_valid_dataframe(self):
        """Test valid DataFrame return type."""
        df = pd.DataFrame({"cash_dividend": [1.0], "stock_dividend": [0.5]})
        result = validate_return_type(df)
        assert isinstance(result, pd.DataFrame)

    @pytest.mark.parametrize("result", [
        None,
        "not a dataframe",
        [1, 2, 3],
        123,
    ])
    def test_validate_return_type_invalid(self, result):
        """Test invalid return types."""
        with pytest.raises(ReturnTypeError):
            validate_return_type(result)

    def test_validate_required_columns_valid(self):
        """Test required columns validation with valid data."""
        df = pd.DataFrame({
            "cash_dividend": [1.0],
            "stock_dividend": [0.5],
            "stock_split": [10.0],
            "ex_date": ["2024-01-01"],
        })
        validate_required_columns(df)

    def test_validate_required_columns_missing(self):
        """Test required columns validation with missing columns."""
        df = pd.DataFrame({
            "cash_dividend": [1.0],
            "stock_dividend": [0.5],
        })
        with pytest.raises(RequiredColumnsError):
            validate_required_columns(df)

    @pytest.mark.parametrize("columns", [
        ["cash_dividend", "stock_dividend"],
        list(REQUIRED_COLUMNS),
    ])
    def test_validate_not_all_nan_valid(self, columns):
        """Test validate_not_all_nan with valid data."""
        df = pd.DataFrame({
            "cash_dividend": [1.0, np.nan],
            "stock_dividend": [0.5, np.nan],
            "stock_split": [10.0, 10.0],
            "ex_date": ["2024-01-01", "2024-01-02"],
        })
        validate_not_all_nan(df, columns)

    def test_validate_not_all_nan_all_nan(self):
        """Test validate_not_all_nan with all NaN columns."""
        df = pd.DataFrame({
            "cash_dividend": [np.nan, np.nan],
            "stock_dividend": [np.nan, np.nan],
            "stock_split": [10.0, 10.0],
            "ex_date": ["2024-01-01", "2024-01-02"],
        })
        with pytest.raises(EmptyDataError):
            validate_not_all_nan(df, ["cash_dividend", "stock_dividend"])


class TestNaNHandling:
    """Test NaN handling in various scenarios."""

    def test_dataframe_with_partial_nan(self):
        """Test DataFrame with some NaN values."""
        df = pd.DataFrame({
            "cash_dividend": [1.0, np.nan, 1.2],
            "stock_dividend": [0.5, np.nan, 0.6],
            "stock_split": [10.0, 10.0, 10.0],
            "ex_date": ["2024-01-01", "2024-06-01", "2024-12-01"],
        })
        result = validate_get_dividend_result(df)
        assert isinstance(result, pd.DataFrame)

    def test_empty_dataframe(self):
        """Test empty DataFrame."""
        df = pd.DataFrame()
        with pytest.raises(EmptyDataError):
            validate_get_dividend_result(df)


class TestFullValidation:
    """Test full validation functions."""

    def test_validate_get_dividend_params_full(self):
        """Test full parameter validation."""
        result = validate_get_dividend_params(
            symbol="000001.XSHE",
        )
        assert result["symbol"] == "000001"

    def test_validate_get_dividend_result_full(self):
        """Test full result validation."""
        df = pd.DataFrame({
            "cash_dividend": [1.0, 1.2, 1.5],
            "stock_dividend": [0.5, 0.6, 0.0],
            "stock_split": [10.0, 10.0, 10.0],
            "ex_date": ["2024-01-01", "2024-06-01", "2024-12-01"],
        })

        result = validate_get_dividend_result(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3

    def test_validate_params_and_result_full(self):
        """Test combined parameter and result validation."""
        params = {
            "symbol": "000001.XSHE",
        }
        df = pd.DataFrame({
            "cash_dividend": [1.0, 1.2],
            "stock_dividend": [0.5, 0.6],
            "stock_split": [10.0, 10.0],
            "ex_date": ["2024-01-01", "2024-06-01"],
        })

        validate_params_and_result(params, df)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])