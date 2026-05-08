"""get_index_daily interface."""
from __future__ import annotations


from typing import Any, Optional

import pandas as pd

from analysis_v2.core.config import MAX_FETCH_COUNT
from analysis_v2.core.interfaces._shared import (
    validate_index_code, validate_date, validate_date_range,
    validate_return_type, validate_required_columns,
    validate_not_all_nan, validate_index_is_datetime,
    ReturnTypeError, RequiredColumnsError, EmptyDataError,
)
from analysis_v2.core.interfaces.exceptions import IndexDailyValidationError

REQUIRED_COLUMNS = frozenset({"open", "high", "low", "close"})


class CountValueError(IndexDailyValidationError):
    pass


def validate_count(count: Any) -> Optional[int]:
    if count is None:
        return None
    if not isinstance(count, int):
        raise CountValueError(f"count参数必须为整数类型，实际：{type(count).__name__}")
    if count <= 0:
        raise CountValueError(f"count必须大于0，实际：{count}")
    if count > MAX_FETCH_COUNT:
        raise CountValueError(f"count不能超过{MAX_FETCH_COUNT}，实际：{count}")
    return count


def validate_get_index_daily_params(
    symbol: Any,
    start_date: Any = None,
    end_date: Any = None,
    count: Any = None,
) -> dict:
    validated_symbol = validate_index_code(symbol)
    validated_start = validate_date(start_date, "start_date")
    validated_end = validate_date(end_date, "end_date")
    validate_date_range(validated_start, validated_end)
    validated_count = validate_count(count)
    if validated_count is not None and (validated_start is not None or validated_end is not None):
        raise IndexDailyValidationError("count 参数与 start_date/end_date 互斥，不能同时指定")
    return {
        "symbol": validated_symbol,
        "start_date": validated_start,
        "end_date": validated_end,
        "count": validated_count,
    }


def validate_get_index_daily_result(result: Any) -> pd.DataFrame:
    df = validate_return_type(result)
    if df.empty:
        raise EmptyDataError("返回数据为空")
    validate_required_columns(df, REQUIRED_COLUMNS)
    validate_index_is_datetime(df)
    validate_not_all_nan(df, ["open", "high", "low", "close", "volume", "amount"])
    return df


def validate_params(params: dict) -> dict:
    return validate_get_index_daily_params(
        symbol=params.get("symbol"),
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
        count=params.get("count"),
    )


def validate_result(result: Any) -> pd.DataFrame:
    return validate_get_index_daily_result(result)


def validate_params_and_result(params: dict, result: Any) -> None:
    validate_params(params)
    validate_result(result)
validate_get_index_daily_params_and_result = validate_params_and_result
