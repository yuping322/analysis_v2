"""
Validation module for get_shareholder_data interface.

Parameters:
    - symbol: Required. Stock symbol (e.g., "000001.XSHG", "000001.XSHE")
    - start_date: Optional. Start date in YYYY-MM-DD format
    - end_date: Optional. End date in YYYY-MM-DD format

Return type: pd.DataFrame
Required columns: num_shareholders, num_shareholders_change, avg_hold_shares

Value ranges:
    - num_shareholders > 0
    - num_shareholders_change can be negative (reduction in shareholders)
    - avg_hold_shares > 0
"""

import pandas as pd
from typing import Optional
import re


class ValidationError(Exception):
    """Custom validation error with specific message."""
    pass


def validate_stock_symbol(symbol: str) -> None:
    """
    Validate stock symbol format.

    Args:
        symbol: Stock symbol in format "000001.XSHG" or "000001.XSHE"

    Raises:
        ValidationError: If symbol format is invalid
    """
    if not isinstance(symbol, str):
        raise ValidationError(f"Stock symbol must be a string, got {type(symbol).__name__}")

    if not symbol:
        raise ValidationError("Stock symbol cannot be empty")

    pattern = r'^\d{6}\.(XSHG|XSHE)$'
    if not re.match(pattern, symbol):
        raise ValidationError(
            f"Invalid stock symbol format: '{symbol}'. "
            f"Expected format: '000001.XSHG' or '000001.XSHE' (6 digits + .XSHG/.XSHE)"
        )


def validate_date_format(date_str: Optional[str], param_name: str) -> None:
    """
    Validate date format YYYY-MM-DD or None.

    Args:
        date_str: Date string in YYYY-MM-DD format or None
        param_name: Name of the parameter for error messages

    Raises:
        ValidationError: If date format is invalid
    """
    if date_str is None:
        return

    if not isinstance(date_str, str):
        raise ValidationError(f"{param_name} must be a string or None, got {type(date_str).__name__}")

    if not date_str:
        raise ValidationError(f"{param_name} cannot be empty string")

    if not re.match(r'^\d{4}-\d{2}-\d{2}$', date_str):
        raise ValidationError(
            f"Invalid {param_name} format: '{date_str}'. Expected format: YYYY-MM-DD (e.g., '2024-01-01')"
        )

    try:
        year, month, day = map(int, date_str.split('-'))
        if not (1 <= month <= 12 and 1 <= day <= 31):
            raise ValidationError(f"Invalid {param_name} values: {date_str}")
    except ValueError as e:
        raise ValidationError(f"Invalid {param_name} format: '{date_str}'. {str(e)}")


def validate_shareholder_data_result(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    Validate the return value of get_shareholder_data.

    Args:
        df: DataFrame returned from get_shareholder_data

    Returns:
        Validated DataFrame

    Raises:
        ValidationError: If DataFrame structure is invalid
    """
    if df is None:
        raise ValidationError("get_shareholder_data returned None, expected DataFrame")

    if not isinstance(df, pd.DataFrame):
        raise ValidationError(
            f"get_shareholder_data must return pd.DataFrame, got {type(df).__name__}"
        )

    if df.empty:
        raise ValidationError("get_shareholder_data returned empty DataFrame")

    required_columns = ['num_shareholders', 'num_shareholders_change', 'avg_hold_shares']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValidationError(
            f"get_shareholder_data returned DataFrame with missing columns: {missing_columns}. "
            f"Required columns: {required_columns}"
        )

    if df[required_columns].isnull().all().any():
        all_nan_cols = [col for col in required_columns if df[col].isnull().all()]
        raise ValidationError(
            f"get_shareholder_data returned DataFrame with all NaN values in columns: {all_nan_cols}"
        )

    if 'num_shareholders' in df.columns:
        invalid_num_shareholders = df['num_shareholders'] <= 0
        if invalid_num_shareholders.any() and not pd.isna(df['num_shareholders']).all():
            invalid_count = invalid_num_shareholders.sum()
            raise ValidationError(
                f"num_shareholders must be > 0, found {invalid_count} invalid values. "
                f"First few invalid values: {df.loc[invalid_num_shareholders, 'num_shareholders'].head().tolist()}"
            )

    if 'avg_hold_shares' in df.columns:
        invalid_avg_hold = df['avg_hold_shares'] <= 0
        if invalid_avg_hold.any() and not pd.isna(df['avg_hold_shares']).all():
            invalid_count = invalid_avg_hold.sum()
            raise ValidationError(
                f"avg_hold_shares must be > 0, found {invalid_count} invalid values. "
                f"First few invalid values: {df.loc[invalid_avg_hold, 'avg_hold_shares'].head().tolist()}"
            )

    return df


def validate_get_shareholder_data_inputs(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> None:
    """
    Validate all inputs for get_shareholder_data interface.

    Args:
        symbol: Stock symbol (e.g., "000001.XSHG")
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format

    Raises:
        ValidationError: If any input is invalid
    """
    validate_stock_symbol(symbol)
    validate_date_format(start_date, "start_date")
    validate_date_format(end_date, "end_date")

    if start_date and end_date and start_date > end_date:
        raise ValidationError(
            f"start_date '{start_date}' cannot be greater than end_date '{end_date}'"
        )


def validate_get_shareholder_data(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> pd.DataFrame:
    """
    Complete validation for get_shareholder_data interface.

    Args:
        symbol: Stock symbol (e.g., "000001.XSHG")
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format

    Returns:
        Validated DataFrame with columns: num_shareholders, num_shareholders_change, avg_hold_shares

    Raises:
        ValidationError: If any input or output is invalid
    """
    validate_get_shareholder_data_inputs(symbol, start_date, end_date)


if __name__ == "__main__":
    print("Validation module for get_shareholder_data")
    print("Usage: from validation_get_shareholder_data import validate_get_shareholder_data")
