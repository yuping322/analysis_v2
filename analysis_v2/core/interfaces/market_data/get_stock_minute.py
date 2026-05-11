"""get_stock_minute interface."""
from __future__ import annotations

from typing import Any

import pandas as pd

from analysis_v2.core.interfaces._quality import check_numeric_columns
from analysis_v2.core.interfaces._shared import (
    validate_date,
    validate_dataframe_values,
    validate_return_type,
    validate_symbol,
)
from analysis_v2.core.interfaces.exceptions import (
    ColumnError,
    EmptyDataError,
    FrequencyError,
    ParameterTypeError,
    StockCodeError,
    StockMinuteValidationError,
)

VALID_FREQUENCIES = frozenset({"1min", "5min", "15min", "30min", "60min"})
REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume", "amount"]


def _validate_freq(freq: str) -> str:
    if not isinstance(freq, str):
        raise ParameterTypeError(f"freq must be a string, got {type(freq).__name__}")
    if freq not in VALID_FREQUENCIES:
        raise FrequencyError(f"Invalid freq: {freq}. Must be one of {VALID_FREQUENCIES}")
    return freq


def validate_stock_minute_params(
    symbol: str,
    date: str,
    freq: str = "5min",
) -> dict[str, Any]:
    return {
        "symbol": validate_symbol(symbol),
        "date": validate_date(date, "date"),
        "freq": _validate_freq(freq),
    }


def validate_stock_minute_result(df: pd.DataFrame) -> pd.DataFrame:
    validated_df = validate_return_type(df)
    missing = set(REQUIRED_COLUMNS) - set(validated_df.columns)
    if missing:
        raise ColumnError(f"Missing required columns: {sorted(missing)}. Required: {REQUIRED_COLUMNS}")
    if validated_df.empty:
        raise EmptyDataError("DataFrame is empty")
    if all(validated_df[col].isna().all() if col in validated_df.columns else True for col in REQUIRED_COLUMNS):
        raise EmptyDataError("DataFrame contains only NaN values in required columns")
    check_numeric_columns(validated_df, REQUIRED_COLUMNS)
    # 验证非负列
    validate_dataframe_values(validated_df, {
        "open": (0, None),
        "high": (0, None),
        "low": (0, None),
        "close": (0, None),
        "volume": (0, None),
        "amount": (0, None),
    })
    return validated_df


def validate_params(params: dict) -> dict:
    return validate_stock_minute_params(
        symbol=params.get("symbol"),
        date=params.get("date"),
        freq=params.get("freq", "5min"),
    )


def validate_result(result: Any) -> pd.DataFrame:
    return validate_stock_minute_result(result)


def validate_params_and_result(params: dict, result: Any) -> None:
    validate_params(params)
    validate_result(result)
validate_stock_minute_params_and_result = validate_params_and_result
