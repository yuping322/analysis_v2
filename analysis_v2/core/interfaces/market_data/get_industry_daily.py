"""get_industry_daily interface."""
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
from analysis_v2.core.interfaces.exceptions import IndustryDailyValidationError

REQUIRED_COLUMNS = frozenset({"open", "high", "low", "close", "change_pct"})


def validate_industry_name(industry_name: Any) -> str:
    if not isinstance(industry_name, str):
        raise IndustryDailyValidationError(f"industry_name必须为字符串类型，实际：{type(industry_name).__name__}")
    industry_name = industry_name.strip()
    if not industry_name:
        raise IndustryDailyValidationError("industry_name不能为空")
    return industry_name


def validate_get_industry_daily_params(
    industry_name: Any,
    start_date: Any = None,
    end_date: Any = None,
) -> dict:
    validated_name = validate_industry_name(industry_name)
    validated_start = validate_date(start_date, "start_date")
    validated_end = validate_date(end_date, "end_date")
    validate_date_range(validated_start, validated_end)
    return {
        "industry_name": validated_name,
        "start_date": validated_start,
        "end_date": validated_end,
    }


def validate_get_industry_daily_result(result: Any) -> pd.DataFrame:
    df = validate_return_type(result)
    if df.empty:
        raise EmptyDataError("返回数据为空")
    validate_required_columns(df, REQUIRED_COLUMNS)
    validate_index_is_datetime(df)
    validate_not_all_nan(df, ["open", "high", "low", "close", "volume", "amount", "change_pct"])
    return df


def validate_params(params: dict) -> dict:
    return validate_get_industry_daily_params(
        industry_name=params.get("industry_name"),
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
    )


def validate_result(result: Any) -> pd.DataFrame:
    return validate_get_industry_daily_result(result)


def validate_params_and_result(params: dict, result: Any) -> None:
    validate_params(params)
    validate_result(result)
validate_get_industry_daily_params_and_result = validate_params_and_result
