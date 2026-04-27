"""pytest tests for get_industry_classification validator."""

import pytest
import pandas as pd
import numpy as np

from .validator import (
    validate_symbols,
    validate_level,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_get_industry_classification_params,
    validate_get_industry_classification_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    IndustryClassificationValidationError,
    SymbolsFormatError,
    LevelError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    VALID_LEVELS,
    REQUIRED_COLUMNS,
)


class TestSymbolsValidation:
    """Test symbols parameter validation."""

    @pytest.mark.parametrize("symbols,expected", [
        (["000001", "600000"], ["000001", "600000"]),
        (["000001.XSHE", "600000.SH"], ["000001", "600000"]),
        (["000001.XSHG", "600000.XSHE"], ["000001", "600000"]),
        (["000001.SZ", "600000.SZ"], ["000001", "600000"]),
        (["000001", "600000"], ["000001", "600000"]),
    ])
    def test_valid_symbols_formats(self, symbols, expected):
        """Test valid symbols formats."""
        result = validate_symbols(symbols)
        assert result == expected

    @pytest.mark.parametrize("symbols", [
        [],
        None,
        "000001",
        123,
        {},
    ])
    def test_invalid_symbols_type(self, symbols):
        """Test invalid symbols types."""
        with pytest.raises((SymbolsFormatError, TypeError)):
            validate_symbols(symbols)

    def test_empty_symbols_list(self):
        """Test empty symbols list."""
        with pytest.raises(SymbolsFormatError):
            validate_symbols([])

    @pytest.mark.parametrize("symbols", [
        ["", "600000"],
        ["000001", ""],
        ["  ", "600000"],
    ])
    def test_empty_string_in_symbols(self, symbols):
        """Test empty string in symbols list."""
        with pytest.raises(SymbolsFormatError):
            validate_symbols(symbols)

    @pytest.mark.parametrize("symbols", [
        ["000001.XHK", "600000"],
        ["000001.XSHEX", "600000"],
        ["ABCDEF", "600000"],
        ["00001", "600000"],
        ["0000001", "600000"],
    ])
    def test_invalid_symbol_format(self, symbols):
        """Test invalid symbol format in list."""
        with pytest.raises(SymbolsFormatError):
            validate_symbols(symbols)


class TestLevelValidation:
    """Test level parameter validation."""

    @pytest.mark.parametrize("level,expected", [
        ("sw_l1", "sw_l1"),
        ("sw_l2", "sw_l2"),
        ("sw_l3", "sw_l3"),
        (None, "sw_l1"),
        ("", "sw_l1"),
        ("  ", "sw_l1"),
    ])
    def test_valid_levels(self, level, expected):
        """Test valid level values."""
        result = validate_level(level)
        assert result == expected

    @pytest.mark.parametrize("level", [
        "sw_l0",
        "sw_l4",
        "SW_L1",
        "Sw_L2",
        "level1",
        123,
        [],
        {},
    ])
    def test_invalid_levels(self, level):
        """Test invalid level values."""
        with pytest.raises((LevelError, TypeError)):
            validate_level(level)


class TestReturnTypeValidation:
    """Test return type validation."""

    def test_validate_return_type_valid_dataframe(self):
        """Test valid DataFrame return type."""
        df = pd.DataFrame({
            "symbol": ["000001"],
            "industry": ["银行"],
            "industry_code": ["801780"]
        })
        result = validate_return_type(df)
        assert isinstance(result, pd.DataFrame)

    @pytest.mark.parametrize("result", [
        None,
        "not a dataframe",
        [1, 2, 3],
        {"symbol": "000001"},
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
            "symbol": ["000001"],
            "industry": ["银行"],
            "industry_code": ["801780"],
        })
        validate_required_columns(df)

    def test_validate_required_columns_missing(self):
        """Test required columns validation with missing columns."""
        df = pd.DataFrame({
            "symbol": ["000001"],
            "industry": ["银行"],
        })
        with pytest.raises(RequiredColumnsError):
            validate_required_columns(df)

    def test_validate_required_columns_empty_dataframe(self):
        """Test required columns validation with empty DataFrame."""
        df = pd.DataFrame()
        validate_required_columns(df)


class TestNotAllNaNValidation:
    """Test validate_not_all_nan."""

    def test_validate_not_all_nan_valid(self):
        """Test validate_not_all_nan with valid data."""
        df = pd.DataFrame({
            "symbol": ["000001", np.nan],
            "industry": ["银行", "半导体"],
            "industry_code": ["801780", "801050"],
        })
        validate_not_all_nan(df, ["symbol", "industry", "industry_code"])

    def test_validate_not_all_nan_all_nan(self):
        """Test validate_not_all_nan with all NaN columns."""
        df = pd.DataFrame({
            "symbol": [np.nan, np.nan],
            "industry": [np.nan, np.nan],
            "industry_code": [np.nan, np.nan],
        })
        with pytest.raises(EmptyDataError):
            validate_not_all_nan(df, ["symbol", "industry", "industry_code"])


class TestNaNHandling:
    """Test NaN handling in various scenarios."""

    def test_dataframe_with_partial_nan(self):
        """Test DataFrame with some NaN values."""
        df = pd.DataFrame({
            "symbol": ["000001", "600000", "000001"],
            "industry": ["银行", "半导体", np.nan],
            "industry_code": ["801780", "801050", "801780"],
        })
        result = validate_get_industry_classification_result(df)
        assert isinstance(result, pd.DataFrame)

    def test_empty_dataframe(self):
        """Test empty DataFrame."""
        df = pd.DataFrame()
        with pytest.raises(EmptyDataError):
            validate_get_industry_classification_result(df)


class TestFullValidation:
    """Test full validation functions."""

    def test_validate_get_industry_classification_params_full(self):
        """Test full parameter validation."""
        result = validate_get_industry_classification_params(
            symbols=["000001.XSHE", "600000.SH"],
            level="sw_l1",
        )
        assert result["symbols"] == ["000001", "600000"]
        assert result["level"] == "sw_l1"

    def test_validate_get_industry_classification_params_default_level(self):
        """Test parameter validation with default level."""
        result = validate_get_industry_classification_params(
            symbols=["000001", "600000"],
        )
        assert result["symbols"] == ["000001", "600000"]
        assert result["level"] == "sw_l1"

    def test_validate_get_industry_classification_result_full(self):
        """Test full result validation."""
        df = pd.DataFrame({
            "symbol": ["000001", "600000"],
            "industry": ["银行", "银行"],
            "industry_code": ["801780", "801780"],
        })

        result = validate_get_industry_classification_result(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2

    def test_validate_params_and_result_full(self):
        """Test combined parameter and result validation."""
        params = {
            "symbols": ["000001.XSHE", "600000.SH"],
            "level": "sw_l2",
        }
        df = pd.DataFrame({
            "symbol": ["000001", "600000"],
            "industry": ["银行", "半导体"],
            "industry_code": ["801780", "801050"],
        })

        validate_params_and_result(params, df)

    def test_validate_params_alias(self):
        """Test validate_params alias function."""
        params = {
            "symbols": ["000001"],
            "level": "sw_l3",
        }
        result = validate_params(params)
        assert result["symbols"] == ["000001"]
        assert result["level"] == "sw_l3"

    def test_validate_result_alias(self):
        """Test validate_result alias function."""
        df = pd.DataFrame({
            "symbol": ["000001"],
            "industry": ["银行"],
            "industry_code": ["801780"],
        })

        result = validate_result(df)
        assert isinstance(result, pd.DataFrame)


class TestRequiredColumnsConstant:
    """Test REQUIRED_COLUMNS constant."""

    def test_required_columns_content(self):
        """Test REQUIRED_COLUMNS contains expected values."""
        assert REQUIRED_COLUMNS == {"symbol", "industry", "industry_code"}


class TestValidLevelsConstant:
    """Test VALID_LEVELS constant."""

    def test_valid_levels_content(self):
        """Test VALID_LEVELS contains expected values."""
        assert VALID_LEVELS == ("sw_l1", "sw_l2", "sw_l3")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
