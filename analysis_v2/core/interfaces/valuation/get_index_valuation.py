"""get_index_valuation interface."""
from __future__ import annotations

from typing import Any

import pandas as pd

from analysis_v2.core.interfaces._shared import (
    EmptyDataError,
    validate_index_code,
    validate_index_is_datetime,
    validate_not_all_nan,
    validate_required_columns,
    validate_return_type,
)
from analysis_v2.core.interfaces.exceptions import GetIndexValuationValidationError

REQUIRED_COLUMNS = frozenset({"pe", "pb"})


def validate_get_index_valuation_params(index_symbol: Any) -> dict:
    return {"index_symbol": validate_index_code(index_symbol)}


def validate_get_index_valuation_result(result: Any) -> pd.DataFrame:
    df = validate_return_type(result)
    if df.empty:
        raise EmptyDataError("返回数据为空")
    validate_required_columns(df, REQUIRED_COLUMNS)
    validate_index_is_datetime(df)
    validate_not_all_nan(df, list(REQUIRED_COLUMNS))
    return df


def validate_params(params: dict) -> dict:
    return validate_get_index_valuation_params(index_symbol=params.get("index_symbol"))


def validate_result(result: Any) -> pd.DataFrame:
    return validate_get_index_valuation_result(result)


def validate_params_and_result(params: dict, result: Any) -> None:
    validate_params(params)
    validate_result(result)
validate_get_index_valuation_params_and_result = validate_params_and_result
