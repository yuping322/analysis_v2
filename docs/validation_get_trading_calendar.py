"""
Validation module for get_trading_calendar interface.

Date format: YYYY-MM-DD or None
Return type: pd.DatetimeIndex (NOT pd.DataFrame)
"""

import pandas as pd
from typing import Optional
import re


class ValidationError(Exception):
    """Custom validation error with specific message."""
    pass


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


def validate_trading_calendar_inputs(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    exchange: Optional[str] = None
) -> None:
    """
    Validate all inputs for get_trading_calendar interface.

    Args:
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
        exchange: Exchange code (e.g., "SSE", "SZSE", "CFFEX", "SHFE", "DCE", "CZCE")

    Raises:
        ValidationError: If any input is invalid
    """
    validate_date_format(start_date)
    validate_date_format(end_date)

    if start_date and end_date and start_date > end_date:
        raise ValidationError(
            f"start_date '{start_date}' cannot be greater than end_date '{end_date}'"
        )

    if exchange is not None:
        if not isinstance(exchange, str):
            raise ValidationError(f"exchange must be a string or None, got {type(exchange).__name__}")
        valid_exchanges = {"SSE", "SZSE", "CFFEX", "SHFE", "DCE", "CZCE", "XSHG", "XSHE"}
        if exchange not in valid_exchanges:
            raise ValidationError(
                f"Invalid exchange: '{exchange}'. Valid exchanges: {valid_exchanges}"
            )


def validate_trading_calendar_result(result: Optional[pd.DatetimeIndex]) -> pd.DatetimeIndex:
    """
    Validate the return value of get_trading_calendar.

    CRITICAL: This function must return pd.DatetimeIndex, NOT pd.DataFrame.

    Args:
        result: DatetimeIndex returned from get_trading_calendar

    Returns:
        Validated DatetimeIndex

    Raises:
        ValidationError: If DatetimeIndex structure is invalid
    """
    if result is None:
        raise ValidationError("get_trading_calendar returned None, expected pd.DatetimeIndex")

    if not isinstance(result, pd.DatetimeIndex):
        raise ValidationError(
            f"get_trading_calendar must return pd.DatetimeIndex, got {type(result).__name__}. "
            f"If you are returning a DataFrame, convert it using df.index or df['date']"
        )

    if len(result) == 0:
        raise ValidationError("get_trading_calendar returned empty DatetimeIndex")

    if result.isna().any():
        raise ValidationError("get_trading_calendar returned DatetimeIndex containing NaT values")

    if not result.is_monotonic_increasing:
        raise ValidationError("get_trading_calendar returned DatetimeIndex that is not sorted ascending")

    return result


def validate_get_trading_calendar(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    exchange: Optional[str] = None
) -> pd.DatetimeIndex:
    """
    Complete validation for get_trading_calendar interface.

    Args:
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
        exchange: Exchange code

    Returns:
        Validated DatetimeIndex

    Raises:
        ValidationError: If any input or output is invalid
    """
    validate_trading_calendar_inputs(start_date, end_date, exchange)
    return validate_trading_calendar_result(None)


if __name__ == "__main__":
    print("Validation module for get_trading_calendar")
    print("Usage: from validation_get_trading_calendar import validate_get_trading_calendar")
    print("CRITICAL: This interface returns pd.DatetimeIndex, NOT pd.DataFrame")