"""pytest tests for get_index_valuation validator."""

import pytest
import pandas as pd
import numpy as np

from .validator import (
    validate_index_symbol,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_index_is_datetime,
    validate_get_index_valuation_params,
    validate_get_index_valuation_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    GetIndexValuationValidationError,
    IndexCodeFormatError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    REQUIRED_COLUMNS,
)


class TestIndexCodeFormat:
    """Test index code format validation."""

    @pytest.mark.parametrize("index_symbol,expected", [
        ("000001", "000001"),
        ("399001", "399001"),
        ("000300", "000300"),
        ("000016", "000016"),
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
    ])
    def test_invalid_index_symbol_formats(self, index_symbol):
        """Test various invalid index symbol formats."""
        with pytest.raises((IndexCodeFormatError, TypeError)):
            validate_index_symbol(index_symbol)


class TestReturnValidation:
    """Test return value validation."""

    def test_validate_return_type_valid_dataframe(self):
        """Test valid DataFrame return type."""
        df = pd.DataFrame({"pe": [10.5], "pb": [1.2]})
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
            "pe": [10.5],
            "pb": [1.2],
        })
        validate_required_columns(df)

    def test_validate_required_columns_missing(self):
        """Test required columns validation with missing columns."""
        df = pd.DataFrame({
            "pe": [10.5],
        })
        with pytest.raises(RequiredColumnsError):
            validate_required_columns(df)

    @pytest.mark.parametrize("columns", [
        ["pe", "pb"],
        list(REQUIRED_COLUMNS),
    ])
    def test_validate_not_all_nan_valid(self, columns):
        """Test validate_not_all_nan with valid data."""
        df = pd.DataFrame({
            "pe": [10.5, np.nan],
            "pb": [1.2, np.nan],
        })
        validate_not_all_nan(df, columns)

    def test_validate_not_all_nan_all_nan(self):
        """Test validate_not_all_nan with all NaN columns."""
        df = pd.DataFrame({
            "pe": [np.nan, np.nan],
            "pb": [np.nan, np.nan],
        })
        with pytest.raises(EmptyDataError):
            validate_not_all_nan(df, ["pe", "pb"])

    def test_validate_index_is_datetime_valid(self):
        """Test datetime index validation with valid index."""
        df = pd.DataFrame(
            {"pe": [10.5, 11.0], "pb": [1.2, 1.3]},
            index=pd.to_datetime(["2024-01-01", "2024-01-02"])
        )
        validate_index_is_datetime(df)

    def test_validate_index_is_datetime_invalid(self):
        """Test datetime index validation with invalid index."""
        df = pd.DataFrame({"pe": [10.5, 11.0], "pb": [1.2, 1.3]}, index=[1, 2])
        with pytest.raises(ReturnTypeError):
            validate_index_is_datetime(df)


class TestNaNHandling:
    """Test NaN handling in various scenarios."""

    def test_dataframe_with_partial_nan(self):
        """Test DataFrame with some NaN values."""
        df = pd.DataFrame({
            "pe": [10.5, np.nan, 11.0],
            "pb": [1.2, np.nan, 1.3],
        })
        result = validate_get_index_valuation_result(df)
        assert isinstance(result, pd.DataFrame)

    def test_empty_dataframe(self):
        """Test empty DataFrame."""
        df = pd.DataFrame()
        with pytest.raises(EmptyDataError):
            validate_get_index_valuation_result(df)


class TestFullValidation:
    """Test full validation functions."""

    def test_validate_get_index_valuation_params_full(self):
        """Test full parameter validation."""
        result = validate_get_index_valuation_params(
            index_symbol="000001",
        )
        assert result["index_symbol"] == "000001"

    def test_validate_get_index_valuation_result_full(self):
        """Test full result validation."""
        df = pd.DataFrame({
            "pe": [10.5, 11.0, 11.5],
            "pb": [1.2, 1.3, 1.4],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))

        result = validate_get_index_valuation_result(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3

    def test_validate_params_and_result_full(self):
        """Test combined parameter and result validation."""
        params = {
            "index_symbol": "000300",
        }
        df = pd.DataFrame({
            "pe": [12.0, 12.5, 13.0],
            "pb": [1.5, 1.6, 1.7],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))

        validate_params_and_result(params, df)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])