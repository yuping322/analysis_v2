"""
Validation module for get_index_daily interface.

Index symbol format: "000300.XSHG" (6 digits + .XSHG/.XSHE)
Date format: YYYY-MM-DD or None
count parameter: > 0
Return type: pd.DataFrame with columns [open, high, low, close, volume, amount, change_pct]
"""

import pandas as pd
from typing import Optional, List
import re


class ValidationError(Exception):
    """Custom validation error with specific message."""
    pass


def validate_index_symbol(symbol: str) -> None:
    """
    Validate index symbol format.

    Args:
        symbol: Index symbol in format "000300.XSHG" or "399001.XSHE"

    Raises:
        ValidationError: If symbol format is invalid
    """
    if not isinstance(symbol, str):
        raise ValidationError(f"Index symbol must be a string, got {type(symbol).__name__}")

    if not symbol:
        raise ValidationError("Index symbol cannot be empty")

    pattern = r'^\d{6}\.(XSHG|XSHE)$'
    if not re.match(pattern, symbol):
        raise ValidationError(
            f"Invalid index symbol format: '{symbol}'. "
            f"Expected format: '000300.XSHG' or '399001.XSHE' (6 digits + .XSHG/.XSHE)"
        )


def validate_date_format(date_str: Optional[str]) -> None:
    """
    Validate date format YYYY-MM-DD or None.

    Args:
        date_str: Date string in YYYY-MM-DD format or None

    Raises:
        ValidationError: If date format is invalid
    """
    if date_str is None:
        return

    if not isinstance(date_str, str):
        raise ValidationError(f"Date must be a string or None, got {type(date_str).__name__}")

    if not re.match(r'^\d{4}-\d{2}-\d{2}$', date_str):
        raise ValidationError(
            f"Invalid date format: '{date_str}'. Expected format: YYYY-MM-DD (e.g., '2024-01-01')"
        )

    try:
        year, month, day = map(int, date_str.split('-'))
        if not (1 <= month <= 12 and 1 <= day <= 31):
            raise ValidationError(f"Invalid date values: {date_str}")
    except ValueError as e:
        raise ValidationError(f"Invalid date format: '{date_str}'. {str(e)}")


def validate_count(count: Optional[int]) -> None:
    """
    Validate count parameter (must be > 0).

    Args:
        count: Number of records to fetch

    Raises:
        ValidationError: If count is invalid
    """
    if count is None:
        return

    if not isinstance(count, int):
        raise ValidationError(f"Count must be an integer, got {type(count).__name__}")

    if count <= 0:
        raise ValidationError(f"Count must be greater than 0, got {count}")


def validate_index_daily_result(df: Optional[pd.DataFrame], require_change_pct: bool = False) -> pd.DataFrame:
    """
    Validate the return value of get_index_daily.

    Args:
        df: DataFrame returned from get_index_daily
        require_change_pct: Whether change_pct column is required

    Returns:
        Validated DataFrame

    Raises:
        ValidationError: If DataFrame structure is invalid
    """
    if df is None:
        raise ValidationError("get_index_daily returned None, expected DataFrame")

    if not isinstance(df, pd.DataFrame):
        raise ValidationError(
            f"get_index_daily must return pd.DataFrame, got {type(df).__name__}"
        )

    if df.empty:
        raise ValidationError("get_index_daily returned empty DataFrame")

    required_columns = ['open', 'high', 'low', 'close', 'volume', 'amount']
    if require_change_pct:
        required_columns.append('change_pct')

    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValidationError(
            f"get_index_daily returned DataFrame with missing columns: {missing_columns}. "
            f"Required columns: {required_columns}"
        )

    if df[required_columns].isnull().all().any():
        raise ValidationError(
            f"get_index_daily returned DataFrame with all NaN values in columns: "
            f"{[col for col in required_columns if df[col].isnull().all()]}"
        )

    return df


def validate_get_index_daily_inputs(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    count: Optional[int] = None
) -> None:
    """
    Validate all inputs for get_index_daily interface.

    Args:
        symbol: Index symbol (e.g., "000300.XSHG")
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
        count: Number of records to fetch

    Raises:
        ValidationError: If any input is invalid
    """
    validate_index_symbol(symbol)
    validate_date_format(start_date)
    validate_date_format(end_date)
    validate_count(count)

    if start_date and end_date and start_date > end_date:
        raise ValidationError(
            f"start_date '{start_date}' cannot be greater than end_date '{end_date}'"
        )


def validate_get_index_daily(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    count: Optional[int] = None,
    require_change_pct: bool = False
) -> pd.DataFrame:
    """
    Complete validation for get_index_daily interface.

    Args:
        symbol: Index symbol (e.g., "000300.XSHG")
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
        count: Number of records to fetch
        require_change_pct: Whether change_pct column is required

    Returns:
        Validated DataFrame

    Raises:
        ValidationError: If any input or output is invalid
    """
    validate_get_index_daily_inputs(symbol, start_date, end_date, count)
    return validate_index_daily_result(None, require_change_pct)


if __name__ == "__main__":
    print("Validation module for get_index_daily")
    print("Usage: from validation_get_index_daily import validate_get_index_daily")
