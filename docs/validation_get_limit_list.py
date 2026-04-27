"""Validation module for get_limit_list interface.

Limit up/down list validation with symbol, date, and result checks.
"""

import pandas as pd
import re
from typing import Optional, Tuple


class ValidationError(Exception):
    """Custom validation error with specific message."""
    pass


LIMIT_LIST_REQUIRED_COLUMNS = ["limit_type", "limit_count", "open_times", "limit_amount"]
VALID_LIMIT_TYPES = {"涨停", "跌停", "normal", "up", "down", None}


def validate_symbol(symbol: str) -> None:
    """Validate A-share stock code format.

    Args:
        symbol: A-share stock code (e.g., "000001", "600000")

    Raises:
        ValidationError: If symbol format is invalid
    """
    if not isinstance(symbol, str):
        raise ValidationError(f"Symbol must be a string, got {type(symbol).__name__}")

    if not symbol:
        raise ValidationError("Symbol cannot be empty")

    if not re.match(r'^\d{6}$', symbol):
        raise ValidationError(
            f"Invalid symbol format: '{symbol}'. Expected 6-digit A-share stock code (e.g., '000001', '600000')"
        )

    first_three = int(symbol[:3])
    if not ((1 <= first_three <= 599) or (600000 <= int(symbol) <= 605999) or (688001 <= int(symbol) <= 688999)):
        raise ValidationError(
            f"Invalid A-share symbol range: '{symbol}'. "
            f"Valid ranges: 000xxx-099xxx (Shenzhen), 600xxx-605xxx (Shanghai), 688xxx (STAR)"
        )


def validate_date_format(date_str: Optional[str], param_name: str = "date") -> None:
    """Validate date format YYYY-MM-DD or None.

    Args:
        date_str: Date string in YYYY-MM-DD format or None
        param_name: Parameter name for error messages

    Raises:
        ValidationError: If date format is invalid
    """
    if date_str is None:
        return

    if not isinstance(date_str, str):
        raise ValidationError(f"{param_name} must be a string or None, got {type(date_str).__name__}")

    if not re.match(r'^\d{4}-\d{2}-\d{2}$', date_str):
        raise ValidationError(
            f"Invalid {param_name} format: '{date_str}'. Expected YYYY-MM-DD (e.g., '2024-01-01')"
        )

    try:
        year, month, day = map(int, date_str.split('-'))
        if not (1 <= month <= 12 and 1 <= day <= 31):
            raise ValidationError(f"Invalid {param_name} values: {date_str}")
    except ValueError as e:
        raise ValidationError(f"Invalid {param_name} format: '{date_str}'. {str(e)}")


def validate_date_range(
    start_date: Optional[str],
    end_date: Optional[str]
) -> None:
    """Validate date range logic.

    Args:
        start_date: Start date in YYYY-MM-DD format or None
        end_date: End date in YYYY-MM-DD format or None

    Raises:
        ValidationError: If date range is invalid
    """
    if start_date and end_date and start_date > end_date:
        raise ValidationError(
            f"start_date '{start_date}' cannot be greater than end_date '{end_date}'"
        )


def validate_limit_list_result(df: Optional[pd.DataFrame], allow_empty: bool = True) -> pd.DataFrame:
    """Validate the return value of get_limit_list.

    Args:
        df: DataFrame returned from get_limit_list
        allow_empty: Whether to allow empty DataFrame as valid result

    Returns:
        Validated DataFrame

    Raises:
        ValidationError: If DataFrame structure is invalid
    """
    if df is None:
        raise ValidationError("get_limit_list returned None, expected DataFrame")

    if not isinstance(df, pd.DataFrame):
        raise ValidationError(
            f"get_limit_list must return pd.DataFrame, got {type(df).__name__}"
        )

    if df.empty:
        if allow_empty:
            return df
        raise ValidationError("get_limit_list returned empty DataFrame")

    missing_columns = [col for col in LIMIT_LIST_REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValidationError(
            f"get_limit_list returned DataFrame with missing columns: {missing_columns}. "
            f"Required columns: {LIMIT_LIST_REQUIRED_COLUMNS}"
        )

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValidationError(
            f"get_limit_list DataFrame must have DatetimeIndex, got {type(df.index).__name__}"
        )

    if df.index.isna().any():
        raise ValidationError("get_limit_list DataFrame index contains NaT values")

    return df


def validate_limit_list_values(df: pd.DataFrame) -> None:
    """Validate values within limit list data.

    Args:
        df: DataFrame to validate

    Raises:
        ValidationError: If values are invalid
    """
    if df["limit_count"].notna().any():
        invalid_count = df[df["limit_count"].notna() & (df["limit_count"] < 0)]
        if not invalid_count.empty:
            raise ValidationError(
                f"limit_count must be >= 0, found {len(invalid_count)} negative values"
            )

    if df["limit_count"].notna().any():
        non_integer = df[df["limit_count"].notna() & (~df["limit_count"].apply(lambda x: float(x).is_integer() if pd.notna(x) else True))]
        if not non_integer.empty:
            raise ValidationError(
                f"limit_count must be integer, found {len(non_integer)} non-integer values"
            )

    if df["open_times"].notna().any():
        invalid_times = df[df["open_times"].notna() & (df["open_times"] < 0)]
        if not invalid_times.empty:
            raise ValidationError(
                f"open_times must be >= 0, found {len(invalid_times)} negative values"
            )

    if df["limit_amount"].notna().any():
        invalid_amount = df[df["limit_amount"].notna() & (df["limit_amount"] < 0)]
        if not invalid_amount.empty:
            raise ValidationError(
                f"limit_amount must be >= 0, found {len(invalid_amount)} negative values"
            )

    invalid_types = df[~df["limit_type"].isin(VALID_LIMIT_TYPES)]
    if not invalid_types.empty:
        invalid_type_values = invalid_types["limit_type"].unique()
        raise ValidationError(
            f"limit_type must be one of {VALID_LIMIT_TYPES}, found values: {invalid_type_values}"
        )


def validate_get_limit_list_inputs(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> None:
    """Validate all inputs for get_limit_list interface.

    Args:
        symbol: A-share stock code
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format

    Raises:
        ValidationError: If any input is invalid
    """
    validate_symbol(symbol)
    validate_date_format(start_date, "start_date")
    validate_date_format(end_date, "end_date")
    validate_date_range(start_date, end_date)


def validate_get_limit_list(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    result: Optional[pd.DataFrame] = None,
) -> Tuple[bool, Optional[str]]:
    """Complete validation for get_limit_list interface.

    Args:
        symbol: A-share stock code
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
        result: DataFrame returned by the interface

    Returns:
        Tuple of (is_valid, error_message)
    """
    try:
        validate_get_limit_list_inputs(symbol, start_date, end_date)
    except ValidationError as e:
        return False, str(e)

    try:
        df = validate_limit_list_result(result)
        if not df.empty:
            validate_limit_list_values(df)
    except ValidationError as e:
        return False, str(e)

    return True, None


if __name__ == "__main__":
    print("Validation module for get_limit_list")
    print("Usage: from validation_get_limit_list import validate_get_limit_list")
