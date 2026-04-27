"""
Validation module for get_margin_trading interface.

Symbol format: "600000.XSHG" or "000001.XSHE"
Date format: YYYY-MM-DD or None (optional date range)
Return type: pd.DataFrame with columns: margin_balance, margin_buy, margin_repay, short_balance, short_sell
Margin data values must be non-negative numbers (>= 0)
"""

import pandas as pd
from typing import Optional, Dict, Any
import re


class ValidationError(Exception):
    """Custom validation error with specific message."""
    pass


REQUIRED_COLUMNS = ["margin_balance", "margin_buy", "margin_repay", "short_balance", "short_sell"]


def validate_stock_symbol(symbol: str) -> None:
    """
    Validate stock symbol format.

    Args:
        symbol: Stock symbol in format "600000.XSHG" or "000001.XSHE"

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
            f"Expected format: '600000.XSHG' or '000001.XSHE' (6 digits + .XSHG/.XSHE)"
        )


def validate_date_format(date_str: Optional[str], param_name: str) -> None:
    """
    Validate date format YYYY-MM-DD or None.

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
            f"Invalid date format for {param_name}: '{date_str}'. Expected format: YYYY-MM-DD"
        )

    try:
        year, month, day = map(int, date_str.split('-'))
        if not (1 <= month <= 12 and 1 <= day <= 31):
            raise ValidationError(f"Invalid date values for {param_name}: {date_str}")
    except ValueError as e:
        raise ValidationError(f"Invalid date format for {param_name}: '{date_str}'. {str(e)}")


def validate_margin_trading_inputs(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> None:
    """
    Validate all inputs for get_margin_trading interface.

    Args:
        symbol: Stock symbol (e.g., "600000.XSHG")
        start_date: Start date in YYYY-MM-DD format (optional)
        end_date: End date in YYYY-MM-DD format (optional)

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


def validate_margin_trading_result(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    Validate the return value of get_margin_trading.

    Args:
        df: DataFrame returned from get_margin_trading

    Returns:
        Validated DataFrame

    Raises:
        ValidationError: If DataFrame structure is invalid
    """
    if df is None:
        raise ValidationError("get_margin_trading returned None, expected pd.DataFrame")

    if not isinstance(df, pd.DataFrame):
        raise ValidationError(
            f"get_margin_trading must return pd.DataFrame, got {type(df).__name__}"
        )

    if df.empty:
        raise ValidationError("get_margin_trading returned empty DataFrame")

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValidationError(
            f"get_margin_trading returned DataFrame with missing columns: {missing_columns}. "
            f"Required columns: {REQUIRED_COLUMNS}"
        )

    margin_cols = ["margin_balance", "margin_buy", "margin_repay", "short_balance", "short_sell"]
    for col in margin_cols:
        if col in df.columns:
            if df[col].isna().all():
                raise ValidationError(
                    f"get_margin_trading returned DataFrame with all NaN values in column: {col}"
                )
            if (df[col] < 0).any():
                raise ValidationError(
                    f"get_margin_trading returned DataFrame with negative values in column: {col}. "
                    f"All margin trading values must be >= 0"
                )

    return df


def validate_get_margin_trading(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> pd.DataFrame:
    """
    Complete validation for get_margin_trading interface.

    Args:
        symbol: Stock symbol (e.g., "600000.XSHG")
        start_date: Start date in YYYY-MM-DD format (optional)
        end_date: End date in YYYY-MM-DD format (optional)

    Returns:
        Validated DataFrame with columns: margin_balance, margin_buy, margin_repay, short_balance, short_sell

    Raises:
        ValidationError: If any input or output is invalid
    """
    validate_margin_trading_inputs(symbol, start_date, end_date)
    return validate_margin_trading_result(None)


if __name__ == "__main__":
    print("Validation module for get_margin_trading")
    print("Usage: from validation_get_margin_trading import validate_get_margin_trading")
    print("Required columns:", REQUIRED_COLUMNS)
    print("All margin values must be >= 0 (non-negative)")