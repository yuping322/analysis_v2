"""Validation module for get_stock_minute interface.

Provides comprehensive validation for single stock minute-level data including:
- Parameter type checking
- Date format validation (YYYY-MM-DD)
- Enum validation for freq: "1min", "5min", "15min", "30min", "60min"
- Stock code format validation
- Return type checking (pd.DataFrame)
- Required columns checking (open, high, low, close, volume, amount)
- NaN/empty handling

Based on akshare stock_zh_a_sina.py patterns.
"""

import re
from typing import Union, Optional, Dict, Any, List

import pandas as pd


class StockMinuteValidationError(Exception):
    """Base exception for stock minute data validation errors."""
    pass


class ParameterTypeError(StockMinuteValidationError):
    """Raised when parameter type is invalid."""
    pass


class DateFormatError(StockMinuteValidationError):
    """Raised when date format is invalid."""
    pass


class FrequencyError(StockMinuteValidationError):
    """Raised when frequency parameter is invalid."""
    pass


class StockCodeError(StockMinuteValidationError):
    """Raised when stock code format is invalid."""
    pass


class ReturnTypeError(StockMinuteValidationError):
    """Raised when return type is not pd.DataFrame."""
    pass


class ColumnError(StockMinuteValidationError):
    """Raised when required columns are missing."""
    pass


class EmptyDataError(StockMinuteValidationError):
    """Raised when DataFrame is empty or contains only NaN values."""
    pass


VALID_FREQUENCIES = ("1min", "5min", "15min", "30min", "60min")

STOCK_CODE_PATTERN = re.compile(r"^\d{6}(\.XSHG|\.XSHE)?$")

DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume", "amount"]

NUMERIC_COLUMNS = ["open", "high", "low", "close", "volume", "amount"]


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


def validate_date(date: Union[str, None]) -> Optional[str]:
    """Validate date format (YYYY-MM-DD).

    Args:
        date: Date string to validate

    Returns:
        Validated date string or None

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
    return date


def validate_freq(freq: Union[str, None]) -> str:
    """Validate frequency parameter.

    Args:
        freq: Frequency string to validate

    Returns:
        Validated frequency string

    Raises:
        ParameterTypeError: If freq is not a string
        FrequencyError: If freq is not a valid option
    """
    if not isinstance(freq, str):
        raise ParameterTypeError(
            f"freq must be a string, got {type(freq).__name__}"
        )
    if freq not in VALID_FREQUENCIES:
        raise FrequencyError(
            f"Invalid freq: {freq}. Must be one of {VALID_FREQUENCIES}"
        )
    return freq


def validate_return_type(result: object) -> pd.DataFrame:
    """Validate that result is a pandas DataFrame.

    Args:
        result: Object to check

    Returns:
        Validated DataFrame

    Raises:
        ReturnTypeError: If result is not a pd.DataFrame
    """
    if not isinstance(result, pd.DataFrame):
        raise ReturnTypeError(
            f"Expected pd.DataFrame, got {type(result).__name__}"
        )
    return result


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
        StockMinuteValidationError: If numeric columns contain non-numeric data
    """
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                non_numeric = df[~df[col].apply(lambda x: isinstance(x, (int, float)) or pd.isna(x))]
                if not non_numeric.empty:
                    raise StockMinuteValidationError(
                        f"Column '{col}' contains non-numeric values: {non_numeric[col].head().tolist()}"
                    )


def validate_stock_minute_params(
    symbol: str,
    date: str,
    freq: str = "5min",
) -> Dict[str, Any]:
    """Validate all parameters for get_stock_minute interface.

    Args:
        symbol: Stock code (e.g., "000001.XSHE" or "000001")
        date: Date string in YYYY-MM-DD format
        freq: Minute frequency, one of "1min", "5min", "15min", "30min", "60min"

    Returns:
        Dictionary with validated parameters

    Raises:
        ParameterTypeError: If any parameter has wrong type
        StockCodeError: If stock code format is invalid
        DateFormatError: If date format is invalid
        FrequencyError: If frequency is not a valid option
    """
    validated_symbol = validate_symbol(symbol)
    validated_date = validate_date(date)
    validated_freq = validate_freq(freq)

    return {
        "symbol": validated_symbol,
        "date": validated_date,
        "freq": validated_freq,
    }


def validate_stock_minute_result(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the result of get_stock_minute interface.

    Args:
        df: DataFrame returned by get_stock_minute

    Returns:
        Validated DataFrame

    Raises:
        ReturnTypeError: If result is not a DataFrame
        ColumnError: If required columns are missing
        EmptyDataError: If DataFrame is empty
        StockMinuteValidationError: If numeric columns contain invalid data
    """
    validated_df = validate_return_type(df)
    validate_columns(validated_df)
    validate_not_empty(validated_df)
    validate_numeric_columns(validated_df)
    return validated_df


def validate_stock_minute(
    symbol: str,
    date: str,
    freq: str,
    result: pd.DataFrame,
) -> None:
    """Full validation for get_stock_minute interface.

    Validates both input parameters and output result.

    Args:
        symbol: Stock code
        date: Date string in YYYY-MM-DD format
        freq: Minute frequency
        result: DataFrame returned by get_stock_minute

    Raises:
        StockMinuteValidationError: If any validation fails
    """
    validate_stock_minute_params(symbol, date, freq)
    validate_stock_minute_result(result)


def validate_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Validate parameters (alias function).

    Args:
        params: Parameters dictionary

    Returns:
        Validated parameters dictionary
    """
    return validate_stock_minute_params(
        symbol=params.get("symbol"),
        date=params.get("date"),
        freq=params.get("freq", "5min"),
    )


def validate_result(result: Any) -> pd.DataFrame:
    """Validate result (alias function).

    Args:
        result: Interface return result

    Returns:
        Validated DataFrame
    """
    return validate_stock_minute_result(result)


def validate_params_and_result(
    params: Dict[str, Any],
    result: Any,
) -> None:
    """Validate parameters and result.

    Args:
        params: Parameters dictionary
        result: Interface return result

    Raises:
        StockMinuteValidationError: If validation fails
    """
    validate_params(params)
    validate_result(result)


if __name__ == "__main__":
    print("Validation functions for get_stock_minute interface")
    print(f"Valid frequencies: {VALID_FREQUENCIES}")
    print(f"Required columns: {REQUIRED_COLUMNS}")

    test_symbol = "000001.XSHE"
    test_date = "2024-01-15"
    test_freq = "5min"

    print(f"\nTesting validation with:")
    print(f"  symbol: {test_symbol}")
    print(f"  date: {test_date}")
    print(f"  freq: {test_freq}")

    try:
        validate_stock_minute_params(test_symbol, test_date, test_freq)
        print("\nParameter validation passed")
    except StockMinuteValidationError as e:
        print(f"\nParameter validation failed: {e}")

    test_df = pd.DataFrame({
        "open": [10.0, 10.5, 10.3],
        "high": [10.8, 10.9, 10.6],
        "low": [9.8, 10.2, 10.1],
        "close": [10.5, 10.8, 10.4],
        "volume": [1000000, 1200000, 1100000],
        "amount": [10500000, 12960000, 11440000],
    })

    try:
        validate_stock_minute_result(test_df)
        print("Result validation passed")
    except StockMinuteValidationError as e:
        print(f"Result validation failed: {e}")
