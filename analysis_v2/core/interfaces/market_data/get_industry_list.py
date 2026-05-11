"""get_industry_list interface."""
from __future__ import annotations

from typing import Any

from analysis_v2.core.interfaces.exceptions import (
    EmptyDataError,
    IndustryListValidationError,
    LevelError,
    ReturnTypeError,
)

VALID_LEVELS = ("sw_l1", "sw_l2", "sw_l3")


def validate_level(level: Any) -> str:
    if level is None:
        return "sw_l1"
    if not isinstance(level, str):
        raise LevelError(f"level参数必须为字符串类型，实际：{type(level).__name__}")
    level = level.strip()
    if level == "":
        return "sw_l1"
    if level not in VALID_LEVELS:
        raise LevelError(f"level参数非法：{level}，可选：sw_l1/sw_l2/sw_l3")
    return level


def validate_get_industry_list_params(level: Any = "sw_l1") -> dict:
    return {"level": validate_level(level)}


def validate_get_industry_list_result(result: Any) -> list:
    if not isinstance(result, list):
        raise ReturnTypeError(f"返回类型必须为List[str]，实际：{type(result).__name__}")
    for item in result:
        if not isinstance(item, str):
            raise ReturnTypeError(f"返回列表元素必须为字符串类型，实际：{type(item).__name__}")
    if not result:
        raise EmptyDataError("返回数据为空")
    return result


def validate_params(params: dict) -> dict:
    return validate_get_industry_list_params(level=params.get("level", "sw_l1"))


def validate_result(result: Any) -> list:
    return validate_get_industry_list_result(result)


def validate_params_and_result(params: dict, result: Any) -> None:
    validate_params(params)
    validate_result(result)
validate_get_industry_list_params_and_result = validate_params_and_result
