"""pytest tests for get_north_money_holdings validator."""

import pytest
import pandas as pd
import numpy as np

from .validator import (
    validate_symbol,
    validate_date,
    validate_date_range,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_index_is_datetime,
    validate_get_north_money_holdings_params,
    validate_get_north_money_holdings_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    NorthMoneyHoldingsValidationError,
    StockCodeFormatError,
    DateFormatError,
    DateRangeError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    REQUIRED_COLUMNS,
)


class TestStockCodeFormatCompatibility:
    """Test stock code format validation compatibility with various inputs."""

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
        "000001",
        "600000",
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


class TestParameterValidation:
    """Test parameter validation functions."""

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


class TestReturnValidation:
    """Test return value validation."""

    def test_validate_return_type_valid_dataframe(self):
        """Test valid DataFrame return type."""
        df = pd.DataFrame({
            "hold_shares": [1.0],
            "hold_ratio": [0.5],
            "hold_amount": [1000.0]
        })
        result = validate_return_type(df)
        assert isinstance(result, pd.DataFrame)

    @pytest.mark.parametrize("result", [
        None,
        "not a dataframe",
        [1, 2, 3],
        {"hold_shares": 1.0},
        123,
    ])
    def test_validate_return_type_invalid(self, result):
        """Test invalid return types."""
        with pytest.raises(ReturnTypeError):
            validate_return_type(result)

    def test_validate_required_columns_valid(self):
        """Test required columns validation with valid data."""
        df = pd.DataFrame({
            "hold_shares": [1.0, 2.0],
            "hold_ratio": [0.5, 0.6],
            "hold_amount": [1000.0, 2000.0],
        })
        validate_required_columns(df)

    def test_validate_required_columns_missing(self):
        """Test required columns validation with missing columns."""
        df = pd.DataFrame({
            "hold_shares": [1.0],
            "hold_ratio": [0.5],
        })
        with pytest.raises(RequiredColumnsError):
            validate_required_columns(df)

    def test_validate_required_columns_empty_dataframe(self):
        """Test required columns validation with empty DataFrame."""
        df = pd.DataFrame()
        validate_required_columns(df)

    @pytest.mark.parametrize("columns", [
        ["hold_shares", "hold_ratio", "hold_amount"],
        ["hold_shares", "hold_ratio"],
        ["hold_shares"],
    ])
    def test_validate_not_all_nan_valid(self, columns):
        """Test validate_not_all_nan with valid data."""
        df = pd.DataFrame({
            "hold_shares": [1.0, np.nan],
            "hold_ratio": [0.5, np.nan],
            "hold_amount": [1000.0, 2000.0],
        })
        validate_not_all_nan(df, columns)

    @pytest.mark.parametrize("columns", [
        ["hold_shares", "hold_ratio", "hold_amount"],
        ["hold_shares", "hold_ratio"],
        ["hold_shares"],
    ])
    def test_validate_not_all_nan_all_nan(self, columns):
        """Test validate_not_all_nan with all NaN columns."""
        df = pd.DataFrame({
            "hold_shares": [np.nan, np.nan],
            "hold_ratio": [np.nan, np.nan],
            "hold_amount": [np.nan, np.nan],
        })
        with pytest.raises(EmptyDataError):
            validate_not_all_nan(df, columns)

    def test_validate_index_is_datetime_valid(self):
        """Test datetime index validation with valid index."""
        df = pd.DataFrame(
            {"hold_shares": [1.0, 2.0], "hold_ratio": [0.5, 0.6], "hold_amount": [1000.0, 2000.0]},
            index=pd.to_datetime(["2024-01-01", "2024-01-02"])
        )
        validate_index_is_datetime(df)

    def test_validate_index_is_datetime_invalid(self):
        """Test datetime index validation with invalid index."""
        df = pd.DataFrame(
            {"hold_shares": [1.0, 2.0], "hold_ratio": [0.5, 0.6], "hold_amount": [1000.0, 2000.0]},
            index=[1, 2]
        )
        with pytest.raises(ReturnTypeError):
            validate_index_is_datetime(df)

    def test_validate_index_is_datetime_empty(self):
        """Test datetime index validation with empty DataFrame."""
        df = pd.DataFrame()
        validate_index_is_datetime(df)


class TestNaNHandling:
    """Test NaN handling in various scenarios."""

    def test_dataframe_with_partial_nan(self):
        """Test DataFrame with some NaN values."""
        df = pd.DataFrame({
            "hold_shares": [1.0, np.nan, 3.0],
            "hold_ratio": [0.5, 0.6, np.nan],
            "hold_amount": [1000.0, 2000.0, 3000.0],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
        result = validate_get_north_money_holdings_result(df)
        assert isinstance(result, pd.DataFrame)

    def test_dataframe_with_all_nan_in_required_column(self):
        """Test DataFrame with all NaN in required column."""
        df = pd.DataFrame({
            "hold_shares": [np.nan, np.nan, np.nan],
            "hold_ratio": [0.5, 0.6, 0.7],
            "hold_amount": [1000.0, 2000.0, 3000.0],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
        with pytest.raises(EmptyDataError):
            validate_get_north_money_holdings_result(df)

    def test_empty_dataframe(self):
        """Test empty DataFrame."""
        df = pd.DataFrame()
        with pytest.raises(EmptyDataError):
            validate_get_north_money_holdings_result(df)


class TestFullValidation:
    """Test full validation functions."""

    def test_validate_get_north_money_holdings_params_full(self):
        """Test full parameter validation."""
        result = validate_get_north_money_holdings_params(
            symbol="000001.XSHE",
            start_date="2024-01-01",
            end_date="2024-12-31",
        )
        assert result["symbol"] == "000001"
        assert result["start_date"] == "2024-01-01"
        assert result["end_date"] == "2024-12-31"

    def test_validate_get_north_money_holdings_params_no_dates(self):
        """Test parameter validation without dates."""
        result = validate_get_north_money_holdings_params(
            symbol="600000.SH",
        )
        assert result["symbol"] == "600000"
        assert result["start_date"] is None
        assert result["end_date"] is None

    def test_validate_get_north_money_holdings_result_full(self):
        """Test full result validation."""
        df = pd.DataFrame({
            "hold_shares": [1000000.0, 1200000.0, 1500000.0],
            "hold_ratio": [0.05, 0.06, 0.07],
            "hold_amount": [50000000.0, 60000000.0, 75000000.0],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))

        result = validate_get_north_money_holdings_result(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3

    def test_validate_params_and_result_full(self):
        """Test combined parameter and result validation."""
        params = {
            "symbol": "000001.XSHE",
            "start_date": "2024-01-01",
            "end_date": "2024-01-03",
        }
        df = pd.DataFrame({
            "hold_shares": [1000000.0, 1200000.0, 1500000.0],
            "hold_ratio": [0.05, 0.06, 0.07],
            "hold_amount": [50000000.0, 60000000.0, 75000000.0],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))

        validate_params_and_result(params, df)

    def test_validate_params_alias(self):
        """Test validate_params alias function."""
        params = {
            "symbol": "000001.XSHE",
            "start_date": "2024-01-01",
            "end_date": "2024-01-03",
        }
        result = validate_params(params)
        assert result["symbol"] == "000001"

    def test_validate_result_alias(self):
        """Test validate_result alias function."""
        df = pd.DataFrame({
            "hold_shares": [1000000.0],
            "hold_ratio": [0.05],
            "hold_amount": [50000000.0],
        }, index=pd.to_datetime(["2024-01-01"]))

        result = validate_result(df)
        assert isinstance(result, pd.DataFrame)


class TestRequiredColumns:
    """Test REQUIRED_COLUMNS constant."""

    def test_required_columns_values(self):
        """Test REQUIRED_COLUMNS contains expected columns."""
        assert REQUIRED_COLUMNS == {"hold_shares", "hold_ratio", "hold_amount"}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])