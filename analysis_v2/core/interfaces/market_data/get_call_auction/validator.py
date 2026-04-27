"""Validation module for get_call_auction interface.

Provides comprehensive validation for call auction data including:
- Parameter type checking
- Date format validation (YYYY-MM-DD)
- Stock code format validation
- Return type checking (pd.DataFrame)
- Required columns checking (price, volume, amount, bid_volume, ask_volume)
- NaN/empty handling

Based on akshare patterns.
"""

import re
from typing import Union, Optional, Dict, Any, List

import pandas as pd

from ..._shared import (
    validate_date,
    validate_return_type,
)
from ..._quality import check_numeric_columns


class CallAuctionValidationError(Exception):
    """Base exception for call auction data validation errors."""
    pass


class ParameterTypeError(CallAuctionValidationError):
    """Raised when parameter type is invalid."""
    pass


class StockCodeError(CallAuctionValidationError):
    """Raised when stock code format is invalid."""
    pass


class ColumnError(CallAuctionValidationError):
    """Raised when required columns are missing."""
    pass


class EmptyDataError(CallAuctionValidationError):
    """Raised when DataFrame is empty or contains only NaN values."""
    pass


STOCK_CODE_PATTERN = re.compile(r"^\d{6}(\.XSHG|\.XSHE)?$")

REQUIRED_COLUMNS = ["price", "volume", "amount", "bid_volume", "ask_volume"]

NUMERIC_COLUMNS = ["price", "volume", "amount", "bid_volume", "ask_volume"]


def validate_symbol(symbol: Union[str, None]) -> str:
    """Validate stock symbol format.

    Args:
        symbol: Stock code to validate

    Returns:
        Validated stock symbol

    Raises:
        ParameterTypeError: If symbol is not a string
        StockCodeError: If symbol format is invalid
    """
    if not isinstance(symbol, str):
        raise ParameterTypeError(
            f"symbol must be a string, got {type(symbol).__name__}"
        )
    if not symbol:
        raise StockCodeError("symbol cannot be empty")
    if not STOCK_CODE_PATTERN.match(symbol):
        if not re.match(r"^\d{6}$", symbol):
            raise StockCodeError(
                f"Invalid stock code format: {symbol}. "
                f"Expected 6-digit code like '000001' or '000001.XSHE'"
            )
    return symbol


def validate_columns(df: pd.DataFrame) -> None:
    """Validate that DataFrame contains all required columns.

    Args:
        df: DataFrame to validate

    Raises:
        ColumnError: If required columns are missing
    """
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ColumnError(
            f"Missing required columns: {sorted(missing)}. "
            f"Required: {REQUIRED_COLUMNS}"
        )


def validate_not_empty(df: pd.DataFrame) -> None:
    """Validate that DataFrame is not empty and has no data issues.

    Args:
        df: DataFrame to validate

    Raises:
        EmptyDataError: If DataFrame is empty or all values are NaN
    """
    if df.empty:
        raise EmptyDataError("DataFrame is empty")

    all_nan = all(
        df[col].isna().all() if col in df.columns else True
        for col in REQUIRED_COLUMNS
    )
    if all_nan:
        raise EmptyDataError("DataFrame contains only NaN values in required columns")


def validate_call_auction_params(
    symbol: str,
    date: str,
) -> Dict[str, Any]:
    """Validate all parameters for get_call_auction interface.

    Args:
        symbol: Stock code (e.g., "000001.XSHE" or "000001")
        date: Date string in YYYY-MM-DD format

    Returns:
        Dictionary with validated parameters

    Raises:
        ParameterTypeError: If any parameter has wrong type
        StockCodeError: If stock code format is invalid
        DateFormatError: If date format is invalid
    """
    validated_symbol = validate_symbol(symbol)
    validated_date = validate_date(date)

    return {
        "symbol": validated_symbol,
        "date": validated_date,
    }


def validate_call_auction_result(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the result of get_call_auction interface.

    Args:
        df: DataFrame returned by get_call_auction

    Returns:
        Validated DataFrame

    Raises:
        ReturnTypeError: If result is not a DataFrame
        ColumnError: If required columns are missing
        EmptyDataError: If DataFrame is empty
        CallAuctionValidationError: If numeric columns contain invalid data
    """
    validated_df = validate_return_type(df)
    validate_columns(validated_df)
    validate_not_empty(validated_df)
    check_numeric_columns(validated_df, NUMERIC_COLUMNS)
    return validated_df


def validate_call_auction(
    symbol: str,
    date: str,
    result: pd.DataFrame,
) -> None:
    """Full validation for get_call_auction interface.

    Validates both input parameters and output result.

    Args:
        symbol: Stock code
        date: Date string in YYYY-MM-DD format
        result: DataFrame returned by get_call_auction

    Raises:
        CallAuctionValidationError: If any validation fails
    """
    validate_call_auction_params(symbol, date)
    validate_call_auction_result(result)


def validate_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Validate parameters (alias function).

    Args:
        params: Parameters dictionary

    Returns:
        Validated parameters dictionary
    """
    return validate_call_auction_params(
        symbol=params.get("symbol"),
        date=params.get("date"),
    )


def validate_result(result: Any) -> pd.DataFrame:
    """Validate result (alias function).

    Args:
        result: Interface return result

    Returns:
        Validated DataFrame
    """
    return validate_call_auction_result(result)


def validate_params_and_result(
    params: Dict[str, Any],
    result: Any,
) -> None:
    """Validate parameters and result.

    Args:
        params: Parameters dictionary
        result: Interface return result

    Raises:
        CallAuctionValidationError: If validation fails
    """
    validate_params(params)
    validate_result(result)


if __name__ == "__main__":
    print("Validation functions for get_call_auction interface")
    print(f"Required columns: {REQUIRED_COLUMNS}")

    test_symbol = "000001.XSHE"
    test_date = "2024-01-15"

    print(f"\nTesting validation with:")
    print(f"  symbol: {test_symbol}")
    print(f"  date: {test_date}")

    try:
        validate_call_auction_params(test_symbol, test_date)
        print("\nParameter validation passed")
    except CallAuctionValidationError as e:
        print(f"\nParameter validation failed: {e}")

    test_df = pd.DataFrame({
        "price": [10.5, 10.6, 10.7],
        "volume": [100000, 150000, 120000],
        "amount": [1050000, 1590000, 1284000],
        "bid_volume": [80000, 100000, 90000],
        "ask_volume": [20000, 50000, 30000],
    })

    try:
        validate_call_auction_result(test_df)
        print("Result validation passed")
    except CallAuctionValidationError as e:
        print(f"Result validation failed: {e}")
