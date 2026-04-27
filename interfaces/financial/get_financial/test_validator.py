"""pytest tests for get_financial validator."""

import pytest
import pandas as pd
import numpy as np

from .validator import (
    validate_symbol,
    validate_table,
    validate_period,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_get_financial_params,
    validate_get_financial_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    GetFinancialValidationError,
    StockCodeFormatError,
    TableTypeError,
    PeriodTypeError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    VALID_TABLE_TYPES,
    VALID_PERIOD_TYPES,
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

    @pytest.mark.parametrize("table,expected", [
        ("income", "income"),
        ("balance", "balance"),
        ("cashflow", "cashflow"),
        ("INCOME", "income"),
        ("Balance", "balance"),
        (None, "income"),
        ("", "income"),
    ])
    def test_validate_table(self, table, expected):
        """Test table parameter validation."""
        result = validate_table(table)
        assert result == expected

    @pytest.mark.parametrize("table", [
        "invalid",
        "Income Statement",
        "balancesheet",
    ])
    def test_invalid_table_types(self, table):
        """Test invalid table types."""
        with pytest.raises(TableTypeError):
            validate_table(table)

    @pytest.mark.parametrize("period,expected", [
        ("quarterly", "quarterly"),
        ("annual", "annual"),
        ("ttm", "ttm"),
        ("QUARTERLY", "quarterly"),
        ("Annual", "annual"),
        (None, "quarterly"),
        ("", "quarterly"),
    ])
    def test_validate_period(self, period, expected):
        """Test period parameter validation."""
        result = validate_period(period)
        assert result == expected

    @pytest.mark.parametrize("period", [
        "monthly",
        "weekly",
        "year",
        "TTM",
    ])
    def test_invalid_period_types(self, period):
        """Test invalid period types."""
        with pytest.raises(PeriodTypeError):
            validate_period(period)


class TestReturnValidation:
    """Test return value validation."""

    def test_validate_return_type_valid_dataframe(self):
        """Test valid DataFrame return type."""
        df = pd.DataFrame({"revenue": [1.0], "net_profit": [2.0]})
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
            "revenue": [1.0],
            "net_profit": [2.0],
            "total_assets": [100.0],
        })
        validate_required_columns(df)

    def test_validate_required_columns_empty_dataframe(self):
        """Test required columns validation with empty DataFrame."""
        df = pd.DataFrame()
        validate_required_columns(df)

    @pytest.mark.parametrize("columns", [
        ["revenue", "net_profit"],
        ["total_assets", "total_liabilities"],
    ])
    def test_validate_not_all_nan_valid(self, columns):
        """Test validate_not_all_nan with valid data."""
        df = pd.DataFrame({
            "revenue": [1.0, np.nan],
            "net_profit": [2.0, np.nan],
            "total_assets": [100.0, 110.0],
            "total_liabilities": [50.0, 55.0],
        })
        validate_not_all_nan(df, columns)

    def test_validate_not_all_nan_all_nan(self):
        """Test validate_not_all_nan with all NaN columns."""
        df = pd.DataFrame({
            "revenue": [np.nan, np.nan],
            "net_profit": [np.nan, np.nan],
        })
        with pytest.raises(EmptyDataError):
            validate_not_all_nan(df, ["revenue", "net_profit"])


class TestNaNHandling:
    """Test NaN handling in various scenarios."""

    def test_dataframe_with_partial_nan(self):
        """Test DataFrame with some NaN values."""
        df = pd.DataFrame({
            "revenue": [1.0, np.nan, 3.0],
            "net_profit": [2.0, np.nan, 4.0],
            "total_assets": [100.0, 110.0, 120.0],
        })
        result = validate_get_financial_result(df)
        assert isinstance(result, pd.DataFrame)

    def test_empty_dataframe(self):
        """Test empty DataFrame."""
        df = pd.DataFrame()
        with pytest.raises(EmptyDataError):
            validate_get_financial_result(df)


class TestFullValidation:
    """Test full validation functions."""

    def test_validate_get_financial_params_full(self):
        """Test full parameter validation."""
        result = validate_get_financial_params(
            symbol="000001.XSHE",
            table="income",
            period="quarterly",
        )
        assert result["symbol"] == "000001"
        assert result["table"] == "income"
        assert result["period"] == "quarterly"

    def test_validate_get_financial_params_defaults(self):
        """Test parameter validation with defaults."""
        result = validate_get_financial_params(
            symbol="600000.SH",
        )
        assert result["symbol"] == "600000"
        assert result["table"] == "income"
        assert result["period"] == "quarterly"

    def test_validate_get_financial_params_balance_annual(self):
        """Test parameter validation with balance annual."""
        result = validate_get_financial_params(
            symbol="000001.XSHE",
            table="balance",
            period="annual",
        )
        assert result["symbol"] == "000001"
        assert result["table"] == "balance"
        assert result["period"] == "annual"

    def test_validate_get_financial_result_full(self):
        """Test full result validation."""
        df = pd.DataFrame({
            "revenue": [1e10, 1.1e10, 1.2e10],
            "net_profit": [1e9, 1.1e9, 1.2e9],
            "total_assets": [1e11, 1.1e11, 1.2e11],
            "total_liabilities": [5e10, 5.5e10, 6e10],
        })

        result = validate_get_financial_result(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3

    def test_validate_params_and_result_full(self):
        """Test combined parameter and result validation."""
        params = {
            "symbol": "000001.XSHE",
            "table": "income",
            "period": "quarterly",
        }
        df = pd.DataFrame({
            "revenue": [1e10, 1.1e10],
            "net_profit": [1e9, 1.1e9],
            "total_assets": [1e11, 1.1e11],
        })

        validate_params_and_result(params, df)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])