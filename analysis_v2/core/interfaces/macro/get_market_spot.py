"""get_market_spot interface."""
from __future__ import annotations

from typing import Any

import pandas as pd

from analysis_v2.core.interfaces._shared import (
    EmptyDataError,
    validate_date,
    validate_not_all_nan,
    validate_required_columns,
    validate_return_type,
)
from analysis_v2.core.interfaces.exceptions import MarketSpotValidationError

REQUIRED_COLUMNS = frozenset({"name", "close", "change_pct", "volume", "amount"})


def validate_get_market_spot_params(date: Any) -> dict:
    return {"date": validate_date(date, "date")}


def validate_get_market_spot_result(result: Any) -> pd.DataFrame:
    df = validate_return_type(result)
    if df.empty:
        raise EmptyDataError("返回数据为空")
    validate_required_columns(df, REQUIRED_COLUMNS)
    validate_not_all_nan(df, ["close", "change_pct", "volume", "amount"])
    return df


def validate_params(params: dict) -> dict:
    return validate_get_market_spot_params(date=params.get("date"))


def validate_result(result: Any) -> pd.DataFrame:
    return validate_get_market_spot_result(result)


def validate_params_and_result(params: dict, result: Any) -> None:
    validate_params(params)
    validate_result(result)
validate_get_market_spot_params_and_result = validate_params_and_result
