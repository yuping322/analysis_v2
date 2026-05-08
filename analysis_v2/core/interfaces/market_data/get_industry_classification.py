"""get_industry_classification interface."""
from __future__ import annotations


from typing import Any, List

import pandas as pd

from analysis_v2.core.interfaces._shared import (
    validate_symbol, validate_return_type, validate_required_columns,
    validate_not_all_nan, EmptyDataError,
)
from analysis_v2.core.interfaces.exceptions import (
    IndustryClassificationValidationError, SymbolsFormatError, LevelError,
    ReturnTypeError, RequiredColumnsError,
)

VALID_LEVELS = ("sw_l1", "sw_l2", "sw_l3")
REQUIRED_COLUMNS = frozenset({"symbol", "industry", "industry_code"})


def validate_symbols(symbols: Any) -> List[str]:
    if not isinstance(symbols, list):
        raise SymbolsFormatError(f"symbols必须为List[str]类型，实际：{type(symbols).__name__}")
    if not symbols:
        raise SymbolsFormatError("symbols列表不能为空")
    validated = []
    for s in symbols:
        if not isinstance(s, str) or not s.strip():
            raise SymbolsFormatError(f"symbols列表元素必须为非空字符串，实际：{s!r}")
        validated.append(validate_symbol(s))
    return validated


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


def validate_get_industry_classification_params(
    symbols: Any,
    level: Any = "sw_l1",
) -> dict:
    return {
        "symbols": validate_symbols(symbols),
        "level": validate_level(level),
    }


def validate_get_industry_classification_result(result: Any) -> pd.DataFrame:
    df = validate_return_type(result)
    if df.empty:
        raise EmptyDataError("返回数据为空")
    validate_required_columns(df, REQUIRED_COLUMNS)
    validate_not_all_nan(df, list(REQUIRED_COLUMNS))
    return df


def validate_params(params: dict) -> dict:
    return validate_get_industry_classification_params(
        symbols=params.get("symbols"),
        level=params.get("level", "sw_l1"),
    )


def validate_result(result: Any) -> pd.DataFrame:
    return validate_get_industry_classification_result(result)


def validate_params_and_result(params: dict, result: Any) -> None:
    validate_params(params)
    validate_result(result)
validate_get_industry_classification_params_and_result = validate_params_and_result
