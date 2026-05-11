"""get_stock_info interface."""
from __future__ import annotations

from typing import Any

from analysis_v2.core.interfaces._shared import ReturnTypeError, validate_symbol
from analysis_v2.core.interfaces.exceptions import MissingKeyError, StockInfoValidationError

__all__ = ["StockInfoValidationError"]

REQUIRED_KEYS = {"name", "industry", "list_date"}


def validate_get_stock_info_params(symbol: Any) -> dict:
    return {"symbol": validate_symbol(symbol)}


def validate_get_stock_info_result(result: Any) -> dict:
    if not isinstance(result, dict):
        raise ReturnTypeError(f"返回类型必须为dict，实际：{type(result).__name__}")
    missing = REQUIRED_KEYS - set(result.keys())
    if missing:
        raise MissingKeyError(f"返回数据缺少必需键：{missing}，当前键：{list(result.keys())}")
    return result


def validate_params(params: dict) -> dict:
    return validate_get_stock_info_params(symbol=params.get("symbol"))


def validate_result(result: Any) -> dict:
    return validate_get_stock_info_result(result)


def validate_params_and_result(params: dict, result: Any) -> None:
    validate_params(params)
    validate_result(result)
validate_get_stock_info_params_and_result = validate_params_and_result
