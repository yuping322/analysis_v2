"""Validation module for get_north_money_holdings interface.

Northbound holdings data validation including:
- Date format validation (YYYY-MM-DD or None)
- Symbol parameter required
- Return type checking (pd.DataFrame)
- Required columns: hold_shares, hold_ratio, hold_amount
- NaN/empty handling
- Value range validation (hold_ratio: 0-1)

Based on akshare stock_hsgt_individual_em patterns.
"""

import re
from typing import Optional

import pandas as pd


class NorthMoneyHoldingsValidationError(Exception):
    """Base exception for north money holdings validation errors."""
    pass


class ParameterTypeError(NorthMoneyHoldingsValidationError):
    """Raised when parameter type is invalid."""
    pass


class DateFormatError(NorthMoneyHoldingsValidationError):
    """Raised when date format is invalid."""
    pass


class SymbolError(NorthMoneyHoldingsValidationError):
    """Raised when symbol format is invalid."""
    pass


class ReturnTypeError(NorthMoneyHoldingsValidationError):
    """Raised when return type is not pd.DataFrame."""
    pass


class ColumnError(NorthMoneyHoldingsValidationError):
    """Raised when required columns are missing."""
    pass


class EmptyDataError(NorthMoneyHoldingsValidationError):
    """Raised when DataFrame is empty or contains only NaN values."""
    pass


class ValueRangeError(NorthMoneyHoldingsValidationError):
    """Raised when values are out of expected range."""
    pass


REQUIRED_COLUMNS = ["hold_shares", "hold_ratio", "hold_amount"]

DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"

STOCK_CODE_PATTERN = re.compile(r"^\d{6}(\.XSHG|\.XSHE)?$")


def validate_symbol(symbol: str) -> None:
    """Validate stock symbol format.

    Args:
        symbol: Stock code to validate

    Raises:
        ParameterTypeError: If symbol is not a string
        SymbolError: If symbol format is invalid
    """
    if not isinstance(symbol, str):
        raise ParameterTypeError(
            f"symbol must be a string, got {type(symbol).__name__}"
        )
    if not symbol:
        raise SymbolError("symbol cannot be empty")
    if not STOCK_CODE_PATTERN.match(symbol):
        if not re.match(r"^\d{6}$", symbol):
            raise SymbolError(
                f"Invalid stock code format: {symbol}. "
                f"Expected 6-digit code like '000001' or '000001.XSHE'"
            )


def validate_date_str(date_str: Optional[str], param_name: str) -> None:
    """Validate date format (YYYY-MM-DD) or None.

    Args:
        date_str: Date string to validate
        param_name: Name of parameter for error messages

    Raises:
        ParameterTypeError: If date is not a string or None
        DateFormatError: If date format is invalid
    """
    if date_str is None:
        return
    if not isinstance(date_str, str):
        raise ParameterTypeError(
            f"{param_name} must be a string or None, got {type(date_str).__name__}"
        )
    if not date_str:
        return
    if not pd.Timestamp(date_str):
        raise DateFormatError(
            f"Invalid date format: {date_str}. Expected YYYY-MM-DD (e.g., '2024-01-15')"
        )


def validate_date_range(
    start_date: Optional[str],
    end_date: Optional[str]
) -> None:
    """Validate date range is logical.

    Args:
        start_date: Start date string
        end_date: End date string

    Raises:
        DateFormatError: If date range is invalid (end before start)
    """
    if start_date and end_date:
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        if end < start:
            raise DateFormatError(
                f"end_date ({end_date}) cannot be before start_date ({start_date})"
            )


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
    """Validate that DataFrame is not empty.

    Args:
        df: DataFrame to validate

    Raises:
        EmptyDataError: If DataFrame is empty
    """
    if df.empty:
        raise EmptyDataError("DataFrame is empty")


def validate_numeric_columns(df: pd.DataFrame) -> None:
    """Validate that required columns contain numeric data.

    Args:
        df: DataFrame to validate

    Raises:
        NorthMoneyHoldingsValidationError: If columns contain non-numeric data
    """
    for col in REQUIRED_COLUMNS:
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                non_numeric = df[~df[col].apply(lambda x: isinstance(x, (int, float)) or pd.isna(x))]
                if not non_numeric.empty:
                    raise NorthMoneyHoldingsValidationError(
                        f"Column '{col}' contains non-numeric values: {non_numeric[col].head().tolist()}"
                    )


def validate_hold_ratio(df: pd.DataFrame) -> None:
    """Validate that hold_ratio is between 0 and 1.

    Args:
        df: DataFrame to validate

    Raises:
        ValueRangeError: If hold_ratio values are outside [0, 1]
    """
    if "hold_ratio" in df.columns:
        valid_ratios = df["hold_ratio"].dropna()
        if len(valid_ratios) > 0:
            if (valid_ratios < 0).any() or (valid_ratios > 1).any():
                invalid = valid_ratios[(valid_ratios < 0) | (valid_ratios > 1)]
                raise ValueRangeError(
                    f"hold_ratio must be between 0 and 1, found values: {invalid.head().tolist()}"
                )


def validate_north_money_holdings_params(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> None:
    """Validate all parameters for get_north_money_holdings interface.

    Args:
        symbol: Stock code (e.g., "000001.XSHE" or "000001")
        start_date: Start date in YYYY-MM-DD format or None
        end_date: End date in YYYY-MM-DD format or None

    Raises:
        ParameterTypeError: If any parameter has wrong type
        SymbolError: If symbol format is invalid
        DateFormatError: If date format is invalid
    """
    validate_symbol(symbol)
    validate_date_str(start_date, "start_date")
    validate_date_str(end_date, "end_date")
    validate_date_range(start_date, end_date)


def validate_north_money_holdings_result(df: pd.DataFrame) -> None:
    """Validate the result of get_north_money_holdings interface.

    Args:
        df: DataFrame returned by get_north_money_holdings

    Raises:
        ReturnTypeError: If result is not a DataFrame
        ColumnError: If required columns are missing
        EmptyDataError: If DataFrame is empty
        ValueRangeError: If hold_ratio is outside [0, 1]
        NorthMoneyHoldingsValidationError: If numeric columns contain invalid data
    """
    validate_return_type(df)
    if df.empty:
        return
    validate_columns(df)
    validate_not_empty(df)
    validate_numeric_columns(df)
    validate_hold_ratio(df)


def validate_north_money_holdings(
    symbol: str,
    start_date: Optional[str],
    end_date: Optional[str],
    result: pd.DataFrame,
) -> None:
    """Full validation for get_north_money_holdings interface.

    Validates both input parameters and output result.

    Args:
        symbol: Stock code
        start_date: Start date in YYYY-MM-DD format or None
        end_date: End date in YYYY-MM-DD format or None
        result: DataFrame returned by get_north_money_holdings

    Raises:
        NorthMoneyHoldingsValidationError: If any validation fails
    """
    validate_north_money_holdings_params(symbol, start_date, end_date)
    validate_north_money_holdings_result(result)


if __name__ == "__main__":
    print("Validation functions for get_north_money_holdings interface")
    print(f"Required columns: {REQUIRED_COLUMNS}")

    test_symbol = "000001.XSHE"
    test_start = "2024-01-01"
    test_end = "2024-01-31"

    print(f"\nTesting validation with:")
    print(f"  symbol: {test_symbol}")
    print(f"  start_date: {test_start}")
    print(f"  end_date: {test_end}")

    try:
        validate_north_money_holdings_params(test_symbol, test_start, test_end)
        print("\nParameter validation passed")
    except NorthMoneyHoldingsValidationError as e:
        print(f"\nParameter validation failed: {e}")

    test_df = pd.DataFrame({
        "hold_shares": [1000000000.0, 1100000000.0, 1050000000.0],
        "hold_ratio": [0.0523, 0.0541, 0.0535],
        "hold_amount": [15000000000.0, 16500000000.0, 15750000000.0],
    })

    try:
        validate_north_money_holdings_result(test_df)
        print("Result validation passed")
    except NorthMoneyHoldingsValidationError as e:
        print(f"Result validation failed: {e}")