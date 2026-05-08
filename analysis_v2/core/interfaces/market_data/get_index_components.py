"""get_index_components interface."""
from __future__ import annotations


from typing import Any

from analysis_v2.core.interfaces._shared import (
    validate_index_code, validate_date, IndexCodeFormatError,
    DateFormatError, ReturnTypeError,
)
from analysis_v2.core.interfaces.exceptions import IndexComponentsValidationError


def validate_get_index_components_params(
    index_symbol: Any,
    date: Any,
) -> dict:
    return {
        "index_symbol": validate_index_code(index_symbol),
        "date": validate_date(date, "date"),
    }


def validate_get_index_components_result(result: Any) -> list:
    if not isinstance(result, list):
        raise ReturnTypeError(f"返回类型必须为list，实际：{type(result).__name__}")
    for item in result:
        if not isinstance(item, str):
            raise ReturnTypeError(f"股票代码必须为字符串类型，实际：{type(item).__name__}")
    return result


def validate_params(params: dict) -> dict:
    return validate_get_index_components_params(
        index_symbol=params.get("index_symbol"),
        date=params.get("date"),
    )


def validate_result(result: Any) -> list:
    return validate_get_index_components_result(result)


def validate_params_and_result(params: dict, result: Any) -> None:
    validate_params(params)
    validate_result(result)
validate_get_index_components_params_and_result = validate_params_and_result
