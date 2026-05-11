"""get_bond_yield interface."""
from __future__ import annotations

from typing import Any

import pandas as pd

from analysis_v2.core.interfaces._shared import (
    EmptyDataError,
    validate_date,
    validate_date_range,
    validate_index_is_datetime,
    validate_not_all_nan,
    validate_required_columns,
    validate_return_type,
)
from analysis_v2.core.interfaces.exceptions import BondYieldValidationError

REQUIRED_COLUMNS = frozenset({"yield_1y", "yield_5y", "yield_10y", "yield_30y"})


def validate_get_bond_yield_params(
    start_date: Any = None,
    end_date: Any = None,
) -> dict:
    validated_start = validate_date(start_date, "start_date")
    validated_end = validate_date(end_date, "end_date")
    validate_date_range(validated_start, validated_end)
    return {"start_date": validated_start, "end_date": validated_end}


def validate_get_bond_yield_result(result: Any) -> pd.DataFrame:
    df = validate_return_type(result)
    if df.empty:
        raise EmptyDataError("返回数据为空")
    validate_required_columns(df, REQUIRED_COLUMNS)
    validate_index_is_datetime(df)
    validate_not_all_nan(df, list(REQUIRED_COLUMNS))
    return df


def validate_params(params: dict) -> dict:
    return validate_get_bond_yield_params(
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
    )


def validate_result(result: Any) -> pd.DataFrame:
    return validate_get_bond_yield_result(result)


def validate_params_and_result(params: dict, result: Any) -> None:
    validate_params(params)
    validate_result(result)
validate_get_bond_yield_params_and_result = validate_params_and_result
