"""Validation module for get_market_spot interface."""

from datetime import datetime
from typing import Optional, Tuple

import pandas as pd


def validate_date(date: Optional[str]) -> Tuple[Optional[datetime], Optional[str]]:
    """Validate and parse date parameter for market spot queries.

    Args:
        date: Date in YYYY-MM-DD format or None

    Returns:
        Tuple of (parsed_date, error_message)
        error_message is None if validation passes

    Raises:
        ValueError: If date format is invalid
    """
    if date is None:
        return None, None

    date_format = "%Y-%m-%d"
    try:
        parsed_date = datetime.strptime(date, date_format)
        return parsed_date, None
    except ValueError:
        return None, f"Invalid date format: '{date}'. Expected YYYY-MM-DD or None"


def validate_result(df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
    """Validate the returned DataFrame from get_market_spot.

    Args:
        df: DataFrame returned by get_market_spot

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
        "name",
        "close",
        "change_pct",
        "volume",
        "amount",
        "market_cap",
        "pe_ratio",
        "pb_ratio",
        "turnover_rate",
    ]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        return False, f"Missing required columns: {missing_columns}"

    numeric_columns = ["close", "change_pct", "volume", "amount", "market_cap", "pe_ratio", "pb_ratio", "turnover_rate"]
    for col in numeric_columns:
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                return False, f"Column '{col}' must be numeric type"

    if "change_pct" in df.columns:
        valid_mask = df["change_pct"].notna()
        if not valid_mask.all():
            invalid_count = (~valid_mask).sum()
            return False, f"Column 'change_pct' has {invalid_count} NaN values"

    if "turnover_rate" in df.columns:
        valid_mask = df["turnover_rate"].notna() & (df["turnover_rate"] >= 0) & (df["turnover_rate"] <= 100)
        if not valid_mask.all():
            invalid_count = (~valid_mask).sum()
            return False, f"Column 'turnover_rate' contains values outside valid range [0, 100]: {invalid_count} invalid values"

    return True, None


def validate_interface(
    date: Optional[str] = None,
    result: Optional[pd.DataFrame] = None,
) -> Tuple[bool, Optional[str]]:
    """Complete validation for get_market_spot interface.

    Args:
        date: Date in YYYY-MM-DD format or None (for latest available)
        result: DataFrame returned by the interface

    Returns:
        Tuple of (is_valid, error_message)
    """
    _, date_error = validate_date(date)
    if date_error:
        return False, date_error

    is_valid, result_error = validate_result(result)
    if not is_valid:
        return False, result_error

    return True, None
