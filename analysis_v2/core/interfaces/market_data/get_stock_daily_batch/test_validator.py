"""pytest tests for get_stock_daily_batch validator."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from .validator import (
    validate_symbols,
    validate_symbol,
    validate_date,
    validate_adjust,
    validate_count,
    validate_date_range,
    validate_return_dict,
    validate_return_dict_item,
    validate_return_dict_all_items,
    validate_get_stock_daily_batch_params,
    validate_get_stock_daily_batch_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_index_is_datetime,
    SymbolsTypeError,
    SymbolsEmptyError,
    SymbolsItemError,
    ReturnDictTypeError,
    ReturnDictItemError,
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
    """Test stock code list format validation."""

    @pytest.mark.parametrize("symbols,expected", [
        (["000001.XSHE", "600000.SH"], ["000001", "600000"]),
        (["000001", "600000"], ["000001", "600000"]),
        (["000001.XSHE"], ["000001"]),
        (["600000"], ["600000"]),
    ])
    def test_valid_symbols_formats(self, symbols, expected):
        """Test various valid stock symbol list formats."""
        result = validate_symbols(symbols)
        assert result == expected

    @pytest.mark.parametrize("symbols", [
        [],
        [""],
        [None],
        ["ABCDEF"],
        ["00001"],
    ])
    def test_invalid_symbols_formats(self, symbols):
        """Test various invalid stock symbol list formats."""
        with pytest.raises((SymbolsTypeError, SymbolsEmptyError, SymbolsItemError, StockCodeFormatError)):
            validate_symbols(symbols)

    def test_symbols_too_many(self):
        """Test symbols list with too many items."""
        symbols = [f"{i:06d}" for i in range(101)]
        with pytest.raises(SymbolsTypeError):
            validate_symbols(symbols)

    def test_symbols_with_duplicates(self):
        """Test symbols list with duplicate entries."""
        with pytest.raises(SymbolsItemError):
            validate_symbols(["000001", "000001"])

    def test_symbols_type_error(self):
        """Test symbols with invalid type."""
        with pytest.raises(SymbolsTypeError):
            validate_symbols("000001")

        with pytest.raises(SymbolsTypeError):
            validate_symbols({"000001", "600000"})


class TestParameterValidation:
    """Test parameter validation functions."""

    @pytest.mark.parametrize("date_str,expected", [
        ("2024-01-01", "2024-01-01"),
        ("2024-12-31", "2024-12-31"),
        (None, None),
        ("", None),
    ])
    def test_validate_date(self, date_str, expected):
        """Test date validation."""
        result = validate_date(date_str, "test_date")
        assert result == expected

    @pytest.mark.parametrize("adjust,expected", [
        ("qfq", "qfq"),
        ("hfq", "hfq"),
        ("none", "none"),
        (None, "qfq"),
    ])
    def test_validate_adjust(self, adjust, expected):
        """Test adjust parameter validation."""
        result = validate_adjust(adjust)
        assert result == expected

    @pytest.mark.parametrize("count,expected", [
        (1, 1),
        (100, 100),
        (None, None),
    ])
    def test_validate_count(self, count, expected):
        """Test count parameter validation."""
        result = validate_count(count)
        assert result == expected

    @pytest.mark.parametrize("count", [0, -1, 10001])
    def test_invalid_count_values(self, count):
        """Test invalid count values."""
        with pytest.raises(CountValueError):
            validate_count(count)

    def test_validate_date_range_valid(self):
        """Test valid date range."""
        validate_date_range("2024-01-01", "2024-12-31")

    def test_validate_date_range_invalid(self):
        """Test invalid date range (start > end)."""
        with pytest.raises(DateRangeError):
            validate_date_range("2024-12-31", "2024-01-01")


class TestReturnValidation:
    """Test return value validation."""

    def test_validate_return_dict_valid(self):
        """Test valid dict return type."""
        df = pd.DataFrame({
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
        })
        result = validate_return_dict({"000001": df})
        assert isinstance(result, dict)
        assert "000001" in result

    @pytest.mark.parametrize("result", [
        None,
        "not a dict",
        [1, 2, 3],
        pd.DataFrame(),
    ])
    def test_validate_return_dict_invalid(self, result):
        """Test invalid return types."""
        with pytest.raises(ReturnDictTypeError):
            validate_return_dict(result)

    def test_validate_return_dict_item_valid(self):
        """Test validate_return_dict_item with valid data."""
        df = pd.DataFrame({
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
        })
        result = validate_return_dict_item("000001", df)
        assert isinstance(result, pd.DataFrame)

    def test_validate_return_dict_all_items_valid(self):
        """Test validate_return_dict_all_items with valid data."""
        df = pd.DataFrame({
            "open": [1.0, 2.0],
            "high": [2.0, 3.0],
            "low": [0.5, 1.5],
            "close": [1.5, 2.5],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))

        result = {
            "000001": df,
            "600000": df.copy(),
        }
        validate_return_dict_all_items(result)

    def test_validate_return_dict_all_items_empty(self):
        """Test validate_return_dict_all_items with empty dict."""
        with pytest.raises(EmptyDataError):
            validate_return_dict_all_items({})

    def test_validate_return_dict_all_items_all_empty(self):
        """Test validate_return_dict_all_items with all empty DataFrames."""
        result = {
            "000001": pd.DataFrame(),
            "600000": pd.DataFrame(),
        }
        with pytest.raises(EmptyDataError):
            validate_return_dict_all_items(result)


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
        validate_return_dict_item("000001", df)

    def test_dataframe_with_all_nan_column(self):
        """Test DataFrame with all NaN in required column."""
        df = pd.DataFrame({
            "open": [np.nan, np.nan, np.nan],
            "high": [2.0, 3.0, 4.0],
            "low": [0.5, 1.0, 2.5],
            "close": [1.5, 2.5, 3.5],
        })
        with pytest.raises(EmptyDataError):
            validate_return_dict_all_items({"000001": df})


class TestFullValidation:
    """Test full validation functions."""

    def test_validate_get_stock_daily_batch_params_full(self):
        """Test full parameter validation."""
        result = validate_get_stock_daily_batch_params(
            symbols=["000001.XSHE", "600000.SH"],
            start_date="2024-01-01",
            end_date="2024-12-31",
            adjust="qfq"
        )
        assert result["symbols"] == ["000001", "600000"]
        assert result["start_date"] == "2024-01-01"
        assert result["end_date"] == "2024-12-31"
        assert result["adjust"] == "qfq"
        assert result["count"] is None

    def test_validate_get_stock_daily_batch_params_with_count(self):
        """Test parameter validation with count."""
        result = validate_get_stock_daily_batch_params(
            symbols=["600000.SH"],
            count=100,
            adjust="hfq"
        )
        assert result["symbols"] == ["600000"]
        assert result["count"] == 100
        assert result["adjust"] == "hfq"

    def test_validate_get_stock_daily_batch_params_count_date_conflict(self):
        """Test that count and date range are mutually exclusive."""
        with pytest.raises(StockDailyValidationError):
            validate_get_stock_daily_batch_params(
                symbols=["000001.XSHE"],
                start_date="2024-01-01",
                end_date="2024-12-31",
                count=100
            )

    def test_validate_get_stock_daily_batch_result_full(self):
        """Test full result validation."""
        df = pd.DataFrame({
            "open": [10.0, 11.0, 12.0],
            "high": [11.0, 12.0, 13.0],
            "low": [9.0, 10.0, 11.0],
            "close": [10.5, 11.5, 12.5],
            "volume": [1000000, 1200000, 1500000],
            "amount": [10500000, 13800000, 18000000],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))

        result = validate_get_stock_daily_batch_result({
            "000001": df,
            "600000": df.copy(),
        })
        assert isinstance(result, dict)
        assert len(result) == 2

    def test_validate_params_and_result_full(self):
        """Test combined parameter and result validation."""
        params = {
            "symbols": ["000001.XSHE", "600000.SH"],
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

        validate_params_and_result(params, {"000001": df, "600000": df.copy()})

    def test_validate_params_alias(self):
        """Test validate_params alias function."""
        params = {
            "symbols": ["000001.XSHE", "600000.SH"],
            "start_date": "2024-01-01",
            "end_date": "2024-01-03",
        }
        result = validate_params(params)
        assert result["symbols"] == ["000001", "600000"]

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

        result = validate_result({"000001": df})
        assert isinstance(result, dict)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
