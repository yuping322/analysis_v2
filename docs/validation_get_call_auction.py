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
from typing import Union

import pandas as pd


class CallAuctionValidationError(Exception):
    """Base exception for call auction data validation errors."""

    pass


class ParameterTypeError(CallAuctionValidationError):
    """Raised when parameter type is invalid."""

    pass


class DateFormatError(CallAuctionValidationError):
    """Raised when date format is invalid."""

    pass


class StockCodeError(CallAuctionValidationError):
    """Raised when stock code format is invalid."""

    pass


class ReturnTypeError(CallAuctionValidationError):
    """Raised when return type is not pd.DataFrame."""

    pass


class ColumnError(CallAuctionValidationError):
    """Raised when required columns are missing."""

    pass


class EmptyDataError(CallAuctionValidationError):
    """Raised when DataFrame is empty or contains only NaN values."""

    pass


STOCK_CODE_PATTERN = re.compile(r"^\d{6}(\.XSHG|\.XSHE)?$")

DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

REQUIRED_COLUMNS = ["price", "volume", "amount", "bid_volume", "ask_volume"]

NUMERIC_COLUMNS = ["price", "volume", "amount", "bid_volume", "ask_volume"]


def validate_symbol(symbol: Union[str, None]) -> None:
    """Validate stock symbol format.

    Args:
        symbol: Stock code to validate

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


def validate_date(date: Union[str, None]) -> None:
    """Validate date format (YYYY-MM-DD).

    Args:
        date: Date string to validate

    Raises:
        ParameterTypeError: If date is not a string
        DateFormatError: If date format is invalid
    """
    if not isinstance(date, str):
        raise ParameterTypeError(
            f"date must be a string, got {type(date).__name__}"
        )
    if not date:
        raise DateFormatError("date cannot be empty")
    if not DATE_PATTERN.match(date):
        raise DateFormatError(
            f"Invalid date format: {date}. Expected YYYY-MM-DD (e.g., '2024-01-15')"
        )
    year, month, day = date.split("-")
    year, month, day = int(year), int(month), int(day)
    if not (1 <= month <= 12):
        raise DateFormatError(f"Invalid month: {month}. Must be 1-12")
    if not (1 <= day <= 31):
        raise DateFormatError(f"Invalid day: {day}. Must be 1-31")


def validate_return_type(result: object) -> None:
    """Validate that result is a pandas DataFrame.

    Args:
        result: Object to check

    Raises:
        ReturnTypeError: If result is not a pd.DataFrame
    """
    if not isinstance(result, pd.DataFrame):
        raise ReturnTypeError(
            f"Expected pd.DataFrame, got {type(result).__name__}"
        )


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


def validate_numeric_columns(df: pd.DataFrame) -> None:
    """Validate that numeric columns contain valid numeric data.

    Args:
        df: DataFrame to validate

    Raises:
        CallAuctionValidationError: If numeric columns contain non-numeric data
    """
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                non_numeric = df[~df[col].apply(lambda x: isinstance(x, (int, float)) or pd.isna(x))]
                if not non_numeric.empty:
                    raise CallAuctionValidationError(
                        f"Column '{col}' contains non-numeric values: {non_numeric[col].head().tolist()}"
                    )


def validate_call_auction_params(
    symbol: str,
    date: str,
) -> None:
    """Validate all parameters for get_call_auction interface.

    Args:
        symbol: Stock code (e.g., "000001.XSHE" or "000001")
        date: Date string in YYYY-MM-DD format

    Raises:
        ParameterTypeError: If any parameter has wrong type
        StockCodeError: If stock code format is invalid
        DateFormatError: If date format is invalid
    """
    validate_symbol(symbol)
    validate_date(date)


def validate_call_auction_result(df: pd.DataFrame) -> None:
    """Validate the result of get_call_auction interface.

    Args:
        df: DataFrame returned by get_call_auction

    Raises:
        ReturnTypeError: If result is not a DataFrame
        ColumnError: If required columns are missing
        EmptyDataError: If DataFrame is empty
        CallAuctionValidationError: If numeric columns contain invalid data
    """
    validate_return_type(df)
    validate_columns(df)
    validate_not_empty(df)
    validate_numeric_columns(df)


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