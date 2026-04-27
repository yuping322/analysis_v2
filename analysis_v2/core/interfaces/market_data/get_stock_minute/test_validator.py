"""pytest tests for get_stock_minute validator."""

import pytest
import pandas as pd
import numpy as np

from .validator import (
    validate_symbol,
    validate_date,
    validate_freq,
    validate_return_type,
    validate_columns,
    validate_not_empty,
    validate_numeric_columns,
    validate_stock_minute_params,
    validate_stock_minute_result,
    validate_stock_minute,
    validate_params,
    validate_result,
    validate_params_and_result,
    StockMinuteValidationError,
    ParameterTypeError,
    DateFormatError,
    FrequencyError,
    StockCodeError,
    ReturnTypeError,
    ColumnError,
    EmptyDataError,
    VALID_FREQUENCIES,
    REQUIRED_COLUMNS,
    NUMERIC_COLUMNS,
)


class TestStockCodeFormatCompatibility:
    """Test stock code format validation compatibility with various inputs."""

    @pytest.mark.parametrize("symbol,expected", [
        ("000001", "000001"),
        ("600000", "600000"),
        ("000001.XSHE", "000001.XSHE"),
        ("600000.SH", "600000.SH"),
        ("000001.XSHG", "000001.XSHG"),
    ])
    def test_valid_symbol_formats(self, symbol, expected):
        """Test various valid stock symbol formats."""
        result = validate_symbol(symbol)
        assert result == expected

    @pytest.mark.parametrize("symbol", [
        "",
        "   ",
        None,
        "000001",
        "600000",
        "ABCDEF",
        "00001",
        "0000001",
        "000001.XHK",
    ])
    def test_invalid_symbol_formats(self, symbol):
        """Test various invalid stock symbol formats."""
        with pytest.raises((StockCodeError, ParameterTypeError)):
            validate_symbol(symbol)


class TestParameterValidation:
    """Test parameter validation functions."""

    @pytest.mark.parametrize("date_str,expected", [
        ("2024-01-01", "2024-01-01"),
        ("2024-12-31", "2024-12-31"),
        ("2023-06-15", "2023-06-15"),
    ])
    def test_validate_date(self, date_str, expected):
        """Test date validation."""
        result = validate_date(date_str)
        assert result == expected

    @pytest.mark.parametrize("date_str", [
        "",
        None,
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
        with pytest.raises((DateFormatError, ParameterTypeError)):
            validate_date(date_str)

    @pytest.mark.parametrize("freq,expected", [
        ("1min", "1min"),
        ("5min", "5min"),
        ("15min", "15min"),
        ("30min", "30min"),
        ("60min", "60min"),
    ])
    def test_validate_freq(self, freq, expected):
        """Test frequency validation."""
        result = validate_freq(freq)
        assert result == expected

    @pytest.mark.parametrize("freq", [
        "",
        None,
        "2min",
        "10min",
        "120min",
        "daily",
        "weekly",
        5,
    ])
    def test_invalid_freq_formats(self, freq):
        """Test invalid frequency formats."""
        with pytest.raises((FrequencyError, ParameterTypeError)):
            validate_freq(freq)


class TestReturnValidation:
    """Test return value validation."""

    def test_validate_return_type_valid_dataframe(self):
        """Test valid DataFrame return type."""
        df = pd.DataFrame({
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
            "volume": [1000],
            "amount": [1500],
        })
        result = validate_return_type(df)
        assert isinstance(result, pd.DataFrame)

    @pytest.mark.parametrize("result", [
        None,
        "not a dataframe",
        [1, 2, 3],
        {"open": 1.0},
        123,
    ])
    def test_validate_return_type_invalid(self, result):
        """Test invalid return types."""
        with pytest.raises(ReturnTypeError):
            validate_return_type(result)

    def test_validate_columns_valid(self):
        """Test required columns validation with valid data."""
        df = pd.DataFrame({
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
            "volume": [1000],
            "amount": [1500],
        })
        validate_columns(df)

    def test_validate_columns_missing(self):
        """Test required columns validation with missing columns."""
        df = pd.DataFrame({
            "open": [1.0],
            "close": [1.5],
        })
        with pytest.raises(ColumnError):
            validate_columns(df)

    def test_validate_not_empty_valid(self):
        """Test not_empty validation with valid data."""
        df = pd.DataFrame({
            "open": [1.0, 2.0],
            "high": [2.0, 3.0],
            "low": [0.5, 1.5],
            "close": [1.5, 2.5],
            "volume": [1000, 2000],
            "amount": [1500, 3000],
        })
        validate_not_empty(df)

    def test_validate_not_empty_empty_dataframe(self):
        """Test not_empty validation with empty DataFrame."""
        df = pd.DataFrame()
        with pytest.raises(EmptyDataError):
            validate_not_empty(df)

    def test_validate_not_empty_all_nan(self):
        """Test not_empty validation with all NaN values."""
        df = pd.DataFrame({
            "open": [np.nan, np.nan],
            "high": [np.nan, np.nan],
            "low": [np.nan, np.nan],
            "close": [np.nan, np.nan],
            "volume": [np.nan, np.nan],
            "amount": [np.nan, np.nan],
        })
        with pytest.raises(EmptyDataError):
            validate_not_empty(df)

    def test_validate_numeric_columns_valid(self):
        """Test numeric columns validation with valid data."""
        df = pd.DataFrame({
            "open": [1.0, 2.0],
            "high": [2.0, 3.0],
            "low": [0.5, 1.5],
            "close": [1.5, 2.5],
            "volume": [1000, 2000],
            "amount": [1500, 3000],
        })
        validate_numeric_columns(df)


class TestNaNHandling:
    """Test NaN handling in various scenarios."""

    def test_dataframe_with_partial_nan(self):
        """Test DataFrame with some NaN values."""
        df = pd.DataFrame({
            "open": [1.0, np.nan, 3.0],
            "high": [2.0, 3.0, 4.0],
            "low": [0.5, 1.0, 2.5],
            "close": [1.5, np.nan, 3.5],
            "volume": [1000, 2000, 3000],
            "amount": [1500, 3000, 4500],
        })
        result = validate_stock_minute_result(df)
        assert isinstance(result, pd.DataFrame)

    def test_dataframe_with_all_nan_in_column(self):
        """Test DataFrame with all NaN in one column."""
        df = pd.DataFrame({
            "open": [np.nan, np.nan, np.nan],
            "high": [2.0, 3.0, 4.0],
            "low": [0.5, 1.0, 2.5],
            "close": [1.5, 2.5, 3.5],
            "volume": [1000, 2000, 3000],
            "amount": [1500, 3000, 4500],
        })
        with pytest.raises(EmptyDataError):
            validate_not_empty(df)


class TestFullValidation:
    """Test full validation functions."""

    def test_validate_stock_minute_params_full(self):
        """Test full parameter validation."""
        result = validate_stock_minute_params(
            symbol="000001.XSHE",
            date="2024-01-15",
            freq="5min",
        )
        assert result["symbol"] == "000001.XSHE"
        assert result["date"] == "2024-01-15"
        assert result["freq"] == "5min"

    def test_validate_stock_minute_params_default_freq(self):
        """Test parameter validation with default frequency."""
        result = validate_stock_minute_params(
            symbol="600000.SH",
            date="2024-01-15",
        )
        assert result["symbol"] == "600000.SH"
        assert result["freq"] == "5min"

    def test_validate_stock_minute_result_full(self):
        """Test full result validation."""
        df = pd.DataFrame({
            "open": [10.0, 11.0, 12.0],
            "high": [11.0, 12.0, 13.0],
            "low": [9.0, 10.0, 11.0],
            "close": [10.5, 11.5, 12.5],
            "volume": [1000000, 1200000, 1500000],
            "amount": [10500000, 13800000, 18000000],
        })
        result = validate_stock_minute_result(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3

    def test_validate_stock_minute_full(self):
        """Test full validation."""
        df = pd.DataFrame({
            "open": [10.0, 11.0, 12.0],
            "high": [11.0, 12.0, 13.0],
            "low": [9.0, 10.0, 11.0],
            "close": [10.5, 11.5, 12.5],
            "volume": [1000000, 1200000, 1500000],
            "amount": [10500000, 13800000, 18000000],
        })
        validate_stock_minute(
            symbol="000001.XSHE",
            date="2024-01-15",
            freq="5min",
            result=df,
        )

    def test_validate_params_alias(self):
        """Test validate_params alias function."""
        params = {
            "symbol": "000001.XSHE",
            "date": "2024-01-15",
            "freq": "5min",
        }
        result = validate_params(params)
        assert result["symbol"] == "000001.XSHE"
        assert result["freq"] == "5min"

    def test_validate_result_alias(self):
        """Test validate_result alias function."""
        df = pd.DataFrame({
            "open": [10.0],
            "high": [11.0],
            "low": [9.0],
            "close": [10.5],
            "volume": [1000000],
            "amount": [10500000],
        })
        result = validate_result(df)
        assert isinstance(result, pd.DataFrame)

    def test_validate_params_and_result_full(self):
        """Test combined parameter and result validation."""
        params = {
            "symbol": "000001.XSHE",
            "date": "2024-01-15",
            "freq": "5min",
        }
        df = pd.DataFrame({
            "open": [10.0, 11.0, 12.0],
            "high": [11.0, 12.0, 13.0],
            "low": [9.0, 10.0, 11.0],
            "close": [10.5, 11.5, 12.5],
            "volume": [1000000, 1200000, 1500000],
            "amount": [10500000, 13800000, 18000000],
        })
        validate_params_and_result(params, df)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
