"""pytest tests for get_stock_daily validator."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from .validator import (
    validate_symbol,
    validate_date,
    validate_adjust,
    validate_count,
    validate_date_range,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_index_is_datetime,
    validate_get_stock_daily_params,
    validate_get_stock_daily_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    StockDailyValidationError,
    StockCodeFormatError,
    DateFormatError,
    AdjustTypeError,
    CountValueError,
    DateRangeError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    REQUIRED_COLUMNS,
    VALID_ADJUST_TYPES,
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

    @pytest.mark.parametrize("adjust,expected", [
        ("qfq", "qfq"),
        ("hfq", "hfq"),
        ("none", "none"),
        (None, "qfq"),
        ("", "qfq"),
        ("  ", "qfq"),
    ])
    def test_validate_adjust(self, adjust, expected):
        """Test adjust parameter validation."""
        result = validate_adjust(adjust)
        assert result == expected

    @pytest.mark.parametrize("adjust", [
        "qfq2",
        "hfq2",
        "None",
        "NONE",
        "qfQ",
        "HFQ",
        123,
    ])
    def test_invalid_adjust_types(self, adjust):
        """Test invalid adjust types."""
        with pytest.raises(AdjustTypeError):
            validate_adjust(adjust)

    @pytest.mark.parametrize("count,expected", [
        (1, 1),
        (100, 100),
        (10000, 10000),
        (None, None),
    ])
    def test_validate_count(self, count, expected):
        """Test count parameter validation."""
        result = validate_count(count)
        assert result == expected

    @pytest.mark.parametrize("count", [
        0,
        -1,
        -100,
        10001,
    ])
    def test_invalid_count_values(self, count):
        """Test invalid count values."""
        with pytest.raises(CountValueError):
            validate_count(count)

    @pytest.mark.parametrize("count", [
        1.5,
        "100",
        [100],
        {100},
    ])
    def test_invalid_count_types(self, count):
        """Test invalid count types."""
        with pytest.raises(CountValueError):
            validate_count(count)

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
        df = pd.DataFrame({"open": [1.0], "close": [2.0]})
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

    def test_validate_required_columns_valid(self):
        """Test required columns validation with valid data."""
        df = pd.DataFrame({
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
            "volume": [1000],
        })
        validate_required_columns(df)

    def test_validate_required_columns_missing(self):
        """Test required columns validation with missing columns."""
        df = pd.DataFrame({
            "open": [1.0],
            "close": [1.5],
        })
        with pytest.raises(RequiredColumnsError):
            validate_required_columns(df)

    def test_validate_required_columns_empty_dataframe(self):
        """Test required columns validation with empty DataFrame."""
        df = pd.DataFrame()
        validate_required_columns(df)

    @pytest.mark.parametrize("columns", [
        ["open", "close"],
        ["open", "high", "low", "close"],
        ["volume", "amount"],
    ])
    def test_validate_not_all_nan_valid(self, columns):
        """Test validate_not_all_nan with valid data."""
        df = pd.DataFrame({
            "open": [1.0, np.nan],
            "close": [2.0, np.nan],
            "high": [3.0, 4.0],
            "low": [0.5, 0.6],
        })
        validate_not_all_nan(df, columns)

    @pytest.mark.parametrize("columns", [
        ["open", "close"],
        ["open"],
        ["close"],
    ])
    def test_validate_not_all_nan_all_nan(self, columns):
        """Test validate_not_all_nan with all NaN columns."""
        df = pd.DataFrame({
            "open": [np.nan, np.nan],
            "close": [np.nan, np.nan],
        })
        with pytest.raises(EmptyDataError):
            validate_not_all_nan(df, columns)

    def test_validate_index_is_datetime_valid(self):
        """Test datetime index validation with valid index."""
        df = pd.DataFrame(
            {"open": [1.0, 2.0]},
            index=pd.to_datetime(["2024-01-01", "2024-01-02"])
        )
        validate_index_is_datetime(df)

    def test_validate_index_is_datetime_invalid(self):
        """Test datetime index validation with invalid index."""
        df = pd.DataFrame({"open": [1.0, 2.0]}, index=[1, 2])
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
            "open": [1.0, np.nan, 3.0],
            "high": [2.0, 3.0, 4.0],
            "low": [0.5, 1.0, 2.5],
            "close": [1.5, np.nan, 3.5],
            "volume": [1000, 2000, 3000],
            "amount": [1500, 3000, 4500],
        })
        result = validate_get_stock_daily_result(df)
        assert isinstance(result, pd.DataFrame)

    def test_dataframe_with_all_nan_in_optional_column(self):
        """Test DataFrame with all NaN in optional column."""
        df = pd.DataFrame({
            "open": [1.0, 2.0, 3.0],
            "high": [2.0, 3.0, 4.0],
            "low": [0.5, 1.0, 2.5],
            "close": [1.5, 2.5, 3.5],
            "volume": [np.nan, np.nan, np.nan],
            "amount": [1500, 3000, 4500],
        })
        with pytest.raises(EmptyDataError):
            validate_get_stock_daily_result(df)

    def test_empty_dataframe(self):
        """Test empty DataFrame."""
        df = pd.DataFrame()
        with pytest.raises(EmptyDataError):
            validate_get_stock_daily_result(df)


class TestFullValidation:
    """Test full validation functions."""

    def test_validate_get_stock_daily_params_full(self):
        """Test full parameter validation."""
        result = validate_get_stock_daily_params(
            symbol="000001.XSHE",
            start_date="2024-01-01",
            end_date="2024-12-31",
            adjust="qfq"
        )
        assert result["symbol"] == "000001"
        assert result["start_date"] == "2024-01-01"
        assert result["end_date"] == "2024-12-31"
        assert result["adjust"] == "qfq"
        assert result["count"] is None

    def test_validate_get_stock_daily_params_with_count(self):
        """Test parameter validation with count."""
        result = validate_get_stock_daily_params(
            symbol="600000.SH",
            count=100,
            adjust="hfq"
        )
        assert result["symbol"] == "600000"
        assert result["count"] == 100
        assert result["adjust"] == "hfq"

    def test_validate_get_stock_daily_params_count_date_conflict(self):
        """Test that count and date range are mutually exclusive."""
        with pytest.raises(StockDailyValidationError):
            validate_get_stock_daily_params(
                symbol="000001.XSHE",
                start_date="2024-01-01",
                end_date="2024-12-31",
                count=100
            )

    def test_validate_get_stock_daily_result_full(self):
        """Test full result validation."""
        df = pd.DataFrame({
            "open": [10.0, 11.0, 12.0],
            "high": [11.0, 12.0, 13.0],
            "low": [9.0, 10.0, 11.0],
            "close": [10.5, 11.5, 12.5],
            "volume": [1000000, 1200000, 1500000],
            "amount": [10500000, 13800000, 18000000],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))

        result = validate_get_stock_daily_result(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3

    def test_validate_params_and_result_full(self):
        """Test combined parameter and result validation."""
        params = {
            "symbol": "000001.XSHE",
            "start_date": "2024-01-01",
            "end_date": "2024-01-03",
            "adjust": "qfq"
        }
        df = pd.DataFrame({
            "open": [10.0, 11.0, 12.0],
            "high": [11.0, 12.0, 13.0],
            "low": [9.0, 10.0, 11.0],
            "close": [10.5, 11.5, 12.5],
            "volume": [1000000, 1200000, 1500000],
            "amount": [10500000, 13800000, 18000000],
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
            "open": [10.0],
            "high": [11.0],
            "low": [9.0],
            "close": [10.5],
            "volume": [1000000],
            "amount": [10500000],
        }, index=pd.to_datetime(["2024-01-01"]))

        result = validate_result(df)
        assert isinstance(result, pd.DataFrame)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
