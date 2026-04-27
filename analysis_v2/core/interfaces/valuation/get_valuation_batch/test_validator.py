"""pytest tests for get_valuation_batch validator."""

import pytest
import pandas as pd
import numpy as np

from .validator import (
    validate_symbols,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_get_valuation_batch_params,
    validate_get_valuation_batch_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    GetValuationBatchValidationError,
    SymbolsFormatError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    REQUIRED_COLUMNS,
)


class TestSymbolsFormat:
    """Test symbols list validation."""

    @pytest.mark.parametrize("symbols,expected", [
        (["000001", "600000"], ["000001", "600000"]),
        (["000001.XSHE", "600000.SH"], ["000001", "600000"]),
        (["000001", "600000", "000002"], ["000001", "600000", "000002"]),
        (["000001.XSHG"], ["000001"]),
        (["600000.XSHE"], ["600000"]),
    ])
    def test_valid_symbols_formats(self, symbols, expected):
        """Test various valid symbols formats."""
        result = validate_symbols(symbols)
        assert result == expected

    @pytest.mark.parametrize("symbols", [
        [],
        "",
        "000001",
        None,
        ["ABCDEF"],
        ["00001"],
        ["000001.XHK"],
    ])
    def test_invalid_symbols_formats(self, symbols):
        """Test various invalid symbols formats."""
        with pytest.raises((SymbolsFormatError, TypeError)):
            validate_symbols(symbols)

    def test_symbols_with_invalid_type_in_list(self):
        """Test symbols list with invalid type element."""
        with pytest.raises(SymbolsFormatError):
            validate_symbols([000001, "600000"])

    def test_empty_symbols_list(self):
        """Test empty symbols list."""
        with pytest.raises(SymbolsFormatError):
            validate_symbols([])


class TestReturnValidation:
    """Test return value validation."""

    def test_validate_return_type_valid_dict(self):
        """Test valid dict return type."""
        df1 = pd.DataFrame({"pe_ratio": [1.0], "pb_ratio": [2.0]})
        df2 = pd.DataFrame({"pe_ratio": [3.0], "pb_ratio": [4.0]})
        result = validate_return_type({"000001": df1, "600000": df2})
        assert isinstance(result, dict)
        assert len(result) == 2

    @pytest.mark.parametrize("result", [
        None,
        "not a dict",
        [1, 2, 3],
        123,
        {},
        {"000001": "not a dataframe"},
    ])
    def test_validate_return_type_invalid(self, result):
        """Test invalid return types."""
        with pytest.raises((ReturnTypeError, EmptyDataError)):
            validate_return_type(result)

    def test_validate_required_columns_valid(self):
        """Test required columns validation with valid data."""
        df = pd.DataFrame({
            "pe_ratio": [10.5],
            "pb_ratio": [1.2],
            "ps_ratio": [2.3],
            "pcf_ratio": [8.5],
            "market_cap": [1e10],
            "circulating_market_cap": [8e9],
        })
        validate_required_columns(df, "000001")

    def test_validate_required_columns_missing(self):
        """Test required columns validation with missing columns."""
        df = pd.DataFrame({
            "pe_ratio": [10.5],
            "pb_ratio": [1.2],
        })
        with pytest.raises(RequiredColumnsError):
            validate_required_columns(df, "000001")

    @pytest.mark.parametrize("columns", [
        ["pe_ratio", "pb_ratio"],
        list(REQUIRED_COLUMNS),
    ])
    def test_validate_not_all_nan_valid(self, columns):
        """Test validate_not_all_nan with valid data."""
        df = pd.DataFrame({
            "pe_ratio": [10.5, np.nan],
            "pb_ratio": [1.2, np.nan],
            "ps_ratio": [2.3, 2.4],
            "pcf_ratio": [8.5, 8.6],
            "market_cap": [1e10, 1.1e10],
            "circulating_market_cap": [8e9, 8.5e9],
        })
        validate_not_all_nan(df, "000001", columns)

    def test_validate_not_all_nan_all_nan(self):
        """Test validate_not_all_nan with all NaN columns."""
        df = pd.DataFrame({
            "pe_ratio": [np.nan, np.nan],
            "pb_ratio": [np.nan, np.nan],
        })
        with pytest.raises(EmptyDataError):
            validate_not_all_nan(df, "000001", ["pe_ratio", "pb_ratio"])


class TestNaNHandling:
    """Test NaN handling in various scenarios."""

    def test_dataframe_with_partial_nan(self):
        """Test DataFrame with some NaN values."""
        df = pd.DataFrame({
            "pe_ratio": [10.5, np.nan, 11.0],
            "pb_ratio": [1.2, 1.3, np.nan],
            "ps_ratio": [2.3, 2.4, 2.5],
            "pcf_ratio": [8.5, 8.6, 8.7],
            "market_cap": [1e10, 1.1e10, 1.2e10],
            "circulating_market_cap": [8e9, 8.5e9, 9e9],
        })
        validate_not_all_nan(df, "000001", list(REQUIRED_COLUMNS))

    def test_empty_dataframe(self):
        """Test empty DataFrame."""
        df = pd.DataFrame()
        with pytest.raises(EmptyDataError):
            validate_not_all_nan(df, "000001", list(REQUIRED_COLUMNS))


class TestFullValidation:
    """Test full validation functions."""

    def test_validate_get_valuation_batch_params_full(self):
        """Test full parameter validation."""
        result = validate_get_valuation_batch_params(
            symbols=["000001.XSHE", "600000.SH"],
        )
        assert result["symbols"] == ["000001", "600000"]

    def test_validate_get_valuation_batch_result_full(self):
        """Test full result validation."""
        df1 = pd.DataFrame({
            "pe_ratio": [10.5, 11.0],
            "pb_ratio": [1.2, 1.3],
            "ps_ratio": [2.3, 2.4],
            "pcf_ratio": [8.5, 8.6],
            "market_cap": [1e10, 1.1e10],
            "circulating_market_cap": [8e9, 8.5e9],
        })
        df2 = pd.DataFrame({
            "pe_ratio": [12.0, 12.5],
            "pb_ratio": [1.4, 1.5],
            "ps_ratio": [2.5, 2.6],
            "pcf_ratio": [8.7, 8.8],
            "market_cap": [2e10, 2.1e10],
            "circulating_market_cap": [1.6e10, 1.65e10],
        })
        result = validate_get_valuation_batch_result({"000001": df1, "600000": df2})
        assert isinstance(result, dict)
        assert len(result) == 2

    def test_validate_get_valuation_batch_result_missing_required_columns(self):
        """Test result validation with missing required columns."""
        df1 = pd.DataFrame({
            "pe_ratio": [10.5],
        })
        df2 = pd.DataFrame({
            "pe_ratio": [12.0],
            "pb_ratio": [1.4],
            "ps_ratio": [2.5],
            "pcf_ratio": [8.7],
            "market_cap": [2e10],
            "circulating_market_cap": [1.6e10],
        })
        with pytest.raises(RequiredColumnsError):
            validate_get_valuation_batch_result({"000001": df1, "600000": df2})

    def test_validate_params_and_result_full(self):
        """Test combined parameter and result validation."""
        params = {
            "symbols": ["000001.XSHE", "600000.SH"],
        }
        df1 = pd.DataFrame({
            "pe_ratio": [10.5],
            "pb_ratio": [1.2],
            "ps_ratio": [2.3],
            "pcf_ratio": [8.5],
            "market_cap": [1e10],
            "circulating_market_cap": [8e9],
        })
        df2 = pd.DataFrame({
            "pe_ratio": [12.0],
            "pb_ratio": [1.4],
            "ps_ratio": [2.5],
            "pcf_ratio": [8.7],
            "market_cap": [2e10],
            "circulating_market_cap": [1.6e10],
        })

        validate_params_and_result(params, {"000001": df1, "600000": df2})


if __name__ == "__main__":
    pytest.main([__file__, "-v"])