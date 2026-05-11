"""get_dividend interface."""
from __future__ import annotations

from typing import Any

import pandas as pd

from analysis_v2.core.interfaces._shared import (
    EmptyDataError,
    validate_not_all_nan,
    validate_required_columns,
    validate_return_type,
    validate_symbol,
)
from analysis_v2.core.interfaces.exceptions import GetDividendValidationError

__all__ = ["GetDividendValidationError"]

REQUIRED_COLUMNS = frozenset({"cash_dividend", "stock_dividend", "stock_split", "ex_date"})


def validate_get_dividend_params(symbol: Any) -> dict:
    return {"symbol": validate_symbol(symbol)}


def validate_get_dividend_result(result: Any) -> pd.DataFrame:
    df = validate_return_type(result)
    if df.empty:
        raise EmptyDataError("返回数据为空")
    validate_required_columns(df, REQUIRED_COLUMNS)
    validate_not_all_nan(df, list(REQUIRED_COLUMNS))
    return df


def validate_params(params: dict) -> dict:
    return validate_get_dividend_params(symbol=params.get("symbol"))


def validate_result(result: Any) -> pd.DataFrame:
    return validate_get_dividend_result(result)


def validate_params_and_result(params: dict, result: Any) -> None:
    validate_params(params)
    validate_result(result)
validate_get_dividend_params_and_result = validate_params_and_result
