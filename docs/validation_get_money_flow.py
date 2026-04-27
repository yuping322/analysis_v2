"""Validation module for get_money_flow interface."""

from datetime import datetime
from typing import Optional, Tuple

import pandas as pd


def validate_symbol(symbol: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Validate symbol parameter.

    Args:
        symbol: Stock symbol code

    Returns:
        Tuple of (validated_symbol, error_message)
        error_message is None if validation passes
    """
    if symbol is None or not isinstance(symbol, str):
        return None, "Symbol is required and must be a non-empty string"
    if not symbol.strip():
        return None, "Symbol cannot be empty or whitespace"
    return symbol.strip(), None


def validate_date_range(
    start_date: Optional[str], end_date: Optional[str]
) -> Tuple[Optional[datetime], Optional[datetime], Optional[str]]:
    """Validate and parse date range for money flow queries.

    Args:
        start_date: Start date in YYYY-MM-DD format or None
        end_date: End date in YYYY-MM-DD format or None

    Returns:
        Tuple of (parsed_start, parsed_end, error_message)
        error_message is None if validation passes

    Raises:
        ValueError: If date format is invalid
    """
    if start_date is None and end_date is None:
        return None, None, None

    date_format = "%Y-%m-%d"
    parsed_start = None
    parsed_end = None

    if start_date is not None:
        try:
            parsed_start = datetime.strptime(start_date, date_format)
        except ValueError:
            return None, None, f"Invalid start_date format: '{start_date}'. Expected YYYY-MM-DD"

    if end_date is not None:
        try:
            parsed_end = datetime.strptime(end_date, date_format)
        except ValueError:
            return None, None, f"Invalid end_date format: '{end_date}'. Expected YYYY-MM-DD"

    if parsed_start is not None and parsed_end is not None:
        if parsed_start > parsed_end:
            return None, None, "start_date cannot be after end_date"

    return parsed_start, parsed_end, None


def validate_result(df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
    """Validate the returned DataFrame from get_money_flow.

    Args:
        df: DataFrame returned by get_money_flow

    Returns:
        Tuple of (is_valid, error_message)
        error_message is None if validation passes
    """
    if df is None:
        return False, "Result is None"

    if not isinstance(df, pd.DataFrame):
        return False, f"Expected pd.DataFrame, got {type(df).__name__}"

    if df.empty:
        return True, None

    required_columns = [
        "net_inflow",
        "net_inflow_small",
        "net_inflow_medium",
        "net_inflow_large",
        "net_inflow_super",
    ]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        return False, f"Missing required columns: {missing_columns}"

    for col in required_columns:
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                return False, f"Column '{col}' must be numeric type"

    return True, None


def validate_interface(
    symbol: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    result: Optional[pd.DataFrame] = None,
) -> Tuple[bool, Optional[str]]:
    """Complete validation for get_money_flow interface.

    Args:
        symbol: Stock symbol code (required)
        start_date: Start date in YYYY-MM-DD format or None
        end_date: End date in YYYY-MM-DD format or None
        result: DataFrame returned by the interface

    Returns:
        Tuple of (is_valid, error_message)
    """
    _, symbol_error = validate_symbol(symbol)
    if symbol_error:
        return False, symbol_error

    _, _, date_error = validate_date_range(start_date, end_date)
    if date_error:
        return False, date_error

    is_valid, result_error = validate_result(result)
    if not is_valid:
        return False, result_error

    return True, None
