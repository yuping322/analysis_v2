"""get_trading_calendar interface."""
from __future__ import annotations


from typing import Any

import pandas as pd

from analysis_v2.core.interfaces._shared import (
    validate_date, validate_date_range, EmptyDataError,
)
from analysis_v2.core.interfaces.exceptions import TradingCalendarValidationError


def validate_get_trading_calendar_params(
    start_date: Any = None,
    end_date: Any = None,
) -> dict:
    validated_start = validate_date(start_date, "start_date")
    validated_end = validate_date(end_date, "end_date")
    validate_date_range(validated_start, validated_end)
    return {"start_date": validated_start, "end_date": validated_end}


def validate_get_trading_calendar_result(result: Any) -> pd.DatetimeIndex:
    if not isinstance(result, pd.DatetimeIndex):
        raise TradingCalendarValidationError(
            f"返回类型必须为pd.DatetimeIndex，实际：{type(result).__name__}"
        )
    return result


def validate_params(params: dict) -> dict:
    return validate_get_trading_calendar_params(
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
    )


def validate_result(result: Any) -> pd.DatetimeIndex:
    return validate_get_trading_calendar_result(result)


def validate_params_and_result(params: dict, result: Any) -> None:
    validate_params(params)
    validate_result(result)
validate_get_trading_calendar_params_and_result = validate_params_and_result
