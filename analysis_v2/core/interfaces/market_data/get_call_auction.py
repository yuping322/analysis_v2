"""get_call_auction interface."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from analysis_v2.core.interfaces._quality import check_numeric_columns
from analysis_v2.core.interfaces._shared import validate_date, validate_return_type
from analysis_v2.core.interfaces.exceptions import (
    CallAuctionValidationError,
    ColumnError,
    EmptyDataError,
    ParameterTypeError,
    StockCodeError,
)

STOCK_CODE_PATTERN = re.compile(r"^\d{6}(\.XSHG|\.XSHE)?$")
REQUIRED_COLUMNS = ["price", "volume", "amount", "bid_volume", "ask_volume"]


def _validate_symbol(symbol: str) -> str:
    if not isinstance(symbol, str):
        raise ParameterTypeError(f"symbol must be a string, got {type(symbol).__name__}")
    if not symbol:
        raise StockCodeError("symbol cannot be empty")
    if not STOCK_CODE_PATTERN.match(symbol):
        if not re.match(r"^\d{6}$", symbol):
            raise StockCodeError(f"Invalid stock code format: {symbol}. Expected 6-digit code like '000001' or '000001.XSHE'")
    return symbol


def validate_call_auction_params(
    symbol: str,
    date: str,
) -> dict[str, Any]:
    return {
        "symbol": _validate_symbol(symbol),
        "date": validate_date(date),
    }


def validate_call_auction_result(df: pd.DataFrame) -> pd.DataFrame:
    validated_df = validate_return_type(df)
    missing = set(REQUIRED_COLUMNS) - set(validated_df.columns)
    if missing:
        raise ColumnError(f"Missing required columns: {sorted(missing)}. Required: {REQUIRED_COLUMNS}")
    if validated_df.empty:
        raise EmptyDataError("DataFrame is empty")
    if all(validated_df[col].isna().all() if col in validated_df.columns else True for col in REQUIRED_COLUMNS):
        raise EmptyDataError("DataFrame contains only NaN values in required columns")
    check_numeric_columns(validated_df, REQUIRED_COLUMNS)
    return validated_df


def validate_params(params: dict) -> dict:
    return validate_call_auction_params(
        symbol=params.get("symbol"),
        date=params.get("date"),
    )


def validate_result(result: Any) -> pd.DataFrame:
    return validate_call_auction_result(result)


def validate_params_and_result(params: dict, result: Any) -> None:
    validate_params(params)
    validate_result(result)
validate_call_auction_params_and_result = validate_params_and_result
