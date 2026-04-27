"""Validation code for get_industry_list interface."""

from typing import List, Optional, Literal
import pandas as pd
import numpy as np

IndustryLevel = Literal["sw_l1", "sw_l2", "sw_l3"]
VALID_LEVELS: List[IndustryLevel] = ["sw_l1", "sw_l2", "sw_l3"]


def validate_level(level: str) -> IndustryLevel:
    if level not in VALID_LEVELS:
        raise ValueError(
            f"Invalid level: {level!r}. Must be one of {VALID_LEVELS}"
        )
    return level


def validate_return_type(result, method_name: str = "get_industry_list") -> None:
    if not isinstance(result, list):
        raise TypeError(
            f"{method_name} must return List[str], got {type(result).__name__}"
        )


def validate_list_elements(result: List[str], method_name: str = "get_industry_list") -> None:
    for i, item in enumerate(result):
        if not isinstance(item, str):
            raise TypeError(
                f"{method_name}[{i}] is not a string: {type(item).__name__}"
            )


def validate_no_nan_in_list(result: List[str], method_name: str = "get_industry_list") -> List[str]:
    if any(pd.isna(item) for item in result):
        raise ValueError(f"{method_name} returned list containing NaN values")
    return result


def validate_get_industry_list_response(
    result,
    level: str = "sw_l1",
    allow_empty: bool = False,
) -> List[str]:
    validate_level(level)
    validate_return_type(result)
    validate_list_elements(result)
    result = validate_no_nan_in_list(result)
    if not allow_empty and len(result) == 0:
        raise ValueError(f"get_industry_list(level={level!r}) returned empty list")
    return result


def get_expected_columns() -> List[str]:
    return []


def get_required_list_empty_value() -> List[str]:
    return []


class MockGetIndustryList:
    def __init__(self):
        self._industries = {
            "sw_l1": ["农林牧渔", "采掘", "化工", "钢铁", "有色金属", "电子", "汽车", "房地产"],
            "sw_l2": ["农业", "林业", "渔业", "煤炭开采", "石油开采", "化学制品", "化学纤维", "钢铁冶炼"],
            "sw_l3": ["谷物种植", "蔬菜种植", "牲畜养殖", "煤炭开采业", "焦炭", "化学肥料", "化学农药", "特钢"],
        }

    def get_industry_list(self, level: IndustryLevel = "sw_l1") -> List[str]:
        if level not in VALID_LEVELS:
            raise ValueError(f"Invalid level: {level!r}")
        return self._industries.get(level, [])


if __name__ == "__main__":
    validator = MockGetIndustryList()

    print("Testing get_industry_list validation...")

    for level in VALID_LEVELS:
        result = validator.get_industry_list(level)
        validated = validate_get_industry_list_response(result, level, allow_empty=True)
        print(f"  level={level!r}: {len(validated)} industries")

    try:
        validate_get_industry_list_response(["invalid", 123], "sw_l1")
    except TypeError as e:
        print(f"  TypeError caught as expected: {e}")

    try:
        validate_get_industry_list_response(["good", np.nan], "sw_l1")
    except ValueError as e:
        print(f"  ValueError caught as expected: {e}")

    print("All tests passed.")
