"""pytest tests for get_finance_indicators validator."""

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
    validate_get_finance_indicators_params,
    validate_get_finance_indicators_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    GetFinanceIndicatorsValidationError,
    StockCodeFormatError,
    DateFormatError,
    DateRangeError,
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

    @pytest.mark.parametrize("date_str", [
        "2024-13-01",
        "2024-00-15",
        "2024-01-32",
        "24-01-01",
        "2024/01/01",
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
        df = pd.DataFrame({"roe": [0.1], "roa": [0.05]})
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
            "roe": [0.1],
            "roa": [0.05],
            "gross_profit_margin": [0.3],
            "net_profit_margin": [0.15],
            "debt_to_asset": [0.5],
            "current_ratio": [2.0],
            "quick_ratio": [1.5],
            "asset_turnover": [0.8],
            "inventory_turnover": [3.0],
            "receivables_turnover": [5.0],
        })
        validate_required_columns(df)

    def test_validate_required_columns_missing(self):
        """Test required columns validation with missing columns."""
        df = pd.DataFrame({
            "roe": [0.1],
            "roa": [0.05],
        })
        with pytest.raises(RequiredColumnsError):
            validate_required_columns(df)

    @pytest.mark.parametrize("columns", [
        ["roe", "roa"],
        list(REQUIRED_COLUMNS),
    ])
    def test_validate_not_all_nan_valid(self, columns):
        """Test validate_not_all_nan with valid data."""
        df = pd.DataFrame({
            "roe": [0.1, np.nan],
            "roa": [0.05, np.nan],
            "gross_profit_margin": [0.3, 0.32],
            "net_profit_margin": [0.15, 0.16],
            "debt_to_asset": [0.5, 0.48],
            "current_ratio": [2.0, 2.1],
            "quick_ratio": [1.5, 1.6],
            "asset_turnover": [0.8, 0.82],
            "inventory_turnover": [3.0, 3.1],
            "receivables_turnover": [5.0, 5.1],
        })
        validate_not_all_nan(df, columns)

    def test_validate_not_all_nan_all_nan(self):
        """Test validate_not_all_nan with all NaN columns."""
        df = pd.DataFrame({
            "roe": [np.nan, np.nan],
            "roa": [np.nan, np.nan],
        })
        with pytest.raises(EmptyDataError):
            validate_not_all_nan(df, ["roe", "roa"])

    def test_validate_index_is_datetime_valid(self):
        """Test datetime index validation with valid index."""
        df = pd.DataFrame(
            {"roe": [0.1, 0.11]},
            index=pd.to_datetime(["2024-01-01", "2024-01-02"])
        )
        validate_index_is_datetime(df)

    def test_validate_index_is_datetime_invalid(self):
        """Test datetime index validation with invalid index."""
        df = pd.DataFrame({"roe": [0.1, 0.11]}, index=[1, 2])
        with pytest.raises(ReturnTypeError):
            validate_index_is_datetime(df)


class TestNaNHandling:
    """Test NaN handling in various scenarios."""

    def test_dataframe_with_partial_nan(self):
        """Test DataFrame with some NaN values."""
        df = pd.DataFrame({
            "roe": [0.1, np.nan, 0.11],
            "roa": [0.05, np.nan, 0.055],
            "gross_profit_margin": [0.3, 0.32, 0.34],
            "net_profit_margin": [0.15, 0.16, 0.17],
            "debt_to_asset": [0.5, 0.48, 0.46],
            "current_ratio": [2.0, 2.1, 2.2],
            "quick_ratio": [1.5, 1.6, 1.7],
            "asset_turnover": [0.8, 0.82, 0.84],
            "inventory_turnover": [3.0, 3.1, 3.2],
            "receivables_turnover": [5.0, 5.1, 5.2],
        })
        result = validate_get_finance_indicators_result(df)
        assert isinstance(result, pd.DataFrame)

    def test_empty_dataframe(self):
        """Test empty DataFrame."""
        df = pd.DataFrame()
        with pytest.raises(EmptyDataError):
            validate_get_finance_indicators_result(df)


class TestFullValidation:
    """Test full validation functions."""

    def test_validate_get_finance_indicators_params_full(self):
        """Test full parameter validation."""
        result = validate_get_finance_indicators_params(
            symbol="000001.XSHE",
            start_date="2024-01-01",
            end_date="2024-12-31",
        )
        assert result["symbol"] == "000001"
        assert result["start_date"] == "2024-01-01"
        assert result["end_date"] == "2024-12-31"

    def test_validate_get_finance_indicators_params_optional_dates(self):
        """Test parameter validation with optional dates."""
        result = validate_get_finance_indicators_params(
            symbol="600000.SH",
        )
        assert result["symbol"] == "600000"
        assert result["start_date"] is None
        assert result["end_date"] is None

    def test_validate_get_finance_indicators_result_full(self):
        """Test full result validation."""
        df = pd.DataFrame({
            "roe": [0.1, 0.11, 0.12],
            "roa": [0.05, 0.055, 0.06],
            "gross_profit_margin": [0.3, 0.32, 0.34],
            "net_profit_margin": [0.15, 0.16, 0.17],
            "debt_to_asset": [0.5, 0.48, 0.46],
            "current_ratio": [2.0, 2.1, 2.2],
            "quick_ratio": [1.5, 1.6, 1.7],
            "asset_turnover": [0.8, 0.82, 0.84],
            "inventory_turnover": [3.0, 3.1, 3.2],
            "receivables_turnover": [5.0, 5.1, 5.2],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))

        result = validate_get_finance_indicators_result(df)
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
            "roe": [0.1, 0.11],
            "roa": [0.05, 0.055],
            "gross_profit_margin": [0.3, 0.32],
            "net_profit_margin": [0.15, 0.16],
            "debt_to_asset": [0.5, 0.48],
            "current_ratio": [2.0, 2.1],
            "quick_ratio": [1.5, 1.6],
            "asset_turnover": [0.8, 0.82],
            "inventory_turnover": [3.0, 3.1],
            "receivables_turnover": [5.0, 5.1],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))

        validate_params_and_result(params, df)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])