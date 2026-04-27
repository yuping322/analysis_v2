"""pytest tests for get_industry_list validator."""

import pytest

from .validator import (
    validate_level,
    validate_return_type,
    validate_not_empty,
    validate_get_industry_list_params,
    validate_get_industry_list_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    IndustryListValidationError,
    LevelError,
    ReturnTypeError,
    EmptyDataError,
    VALID_LEVELS,
)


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
        "qfq",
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

    def test_validate_return_type_valid_list(self):
        """Test valid list return type."""
        result = validate_return_type(["银行", "半导体"])
        assert isinstance(result, list)
        assert len(result) == 2

    def test_validate_return_type_empty_list(self):
        """Test empty list return type is valid."""
        result = validate_return_type([])
        assert isinstance(result, list)
        assert len(result) == 0

    @pytest.mark.parametrize("result", [
        None,
        "not a list",
        {"bank": "银行"},
        123,
        (1, 2, 3),
    ])
    def test_validate_return_type_invalid(self, result):
        """Test invalid return types."""
        with pytest.raises(ReturnTypeError):
            validate_return_type(result)

    def test_validate_return_type_with_non_string_element(self):
        """Test list with non-string element."""
        with pytest.raises(ReturnTypeError):
            validate_return_type(["银行", 123, "半导体"])


class TestNotEmptyValidation:
    """Test not empty validation."""

    def test_validate_not_empty_valid(self):
        """Test valid non-empty list."""
        result = validate_not_empty(["银行", "半导体"])
        assert result == ["银行", "半导体"]

    def test_validate_not_empty_empty(self):
        """Test empty list."""
        with pytest.raises(EmptyDataError):
            validate_not_empty([])


class TestFullValidation:
    """Test full validation functions."""

    def test_validate_get_industry_list_params_default(self):
        """Test default parameter validation."""
        result = validate_get_industry_list_params()
        assert result["level"] == "sw_l1"

    def test_validate_get_industry_list_params_sw_l2(self):
        """Test sw_l2 parameter validation."""
        result = validate_get_industry_list_params(level="sw_l2")
        assert result["level"] == "sw_l2"

    def test_validate_get_industry_list_params_sw_l3(self):
        """Test sw_l3 parameter validation."""
        result = validate_get_industry_list_params(level="sw_l3")
        assert result["level"] == "sw_l3"

    def test_validate_get_industry_list_result_valid(self):
        """Test valid result validation."""
        result = validate_get_industry_list_result(["银行", "半导体", "医药生物"])
        assert result == ["银行", "半导体", "医药生物"]

    def test_validate_get_industry_list_result_empty(self):
        """Test empty result validation."""
        with pytest.raises(EmptyDataError):
            validate_get_industry_list_result([])

    def test_validate_params_and_result_full(self):
        """Test combined parameter and result validation."""
        params = {"level": "sw_l2"}
        result = ["银行", "半导体"]
        validate_params_and_result(params, result)

    def test_validate_params_alias(self):
        """Test validate_params alias function."""
        params = {"level": "sw_l3"}
        result = validate_params(params)
        assert result["level"] == "sw_l3"

    def test_validate_result_alias(self):
        """Test validate_result alias function."""
        result_data = ["银行", "半导体"]
        result = validate_result(result_data)
        assert result == result_data


class TestValidLevelsConstant:
    """Test VALID_LEVELS constant."""

    def test_valid_levels_content(self):
        """Test VALID_LEVELS contains expected values."""
        assert VALID_LEVELS == ("sw_l1", "sw_l2", "sw_l3")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
