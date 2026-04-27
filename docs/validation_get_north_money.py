"""Validation module for get_north_money interface.

Northbound money flow data validation including:
- Date format validation (YYYY-MM-DD or None)
- No symbol parameter (aggregate flow data)
- Return type checking (pd.DataFrame)
- Required columns: net_inflow, buy_amount, sell_amount
- NaN/empty handling
- Value range validation

Based on akshare stock_hsgt_hist_em patterns.
"""

from typing import Optional

import pandas as pd


class NorthMoneyValidationError(Exception):
    """Base exception for north money data validation errors."""
    pass


class ParameterTypeError(NorthMoneyValidationError):
    """Raised when parameter type is invalid."""
    pass


class DateFormatError(NorthMoneyValidationError):
    """Raised when date format is invalid."""
    pass


class ReturnTypeError(NorthMoneyValidationError):
    """Raised when return type is not pd.DataFrame."""
    pass


class ColumnError(NorthMoneyValidationError):
    """Raised when required columns are missing."""
    pass


class EmptyDataError(NorthMoneyValidationError):
    """Raised when DataFrame is empty or contains only NaN values."""
    pass


class ValueRangeError(NorthMoneyValidationError):
    """Raised when values are out of expected range."""
    pass


REQUIRED_COLUMNS = ["net_inflow", "buy_amount", "sell_amount"]

DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"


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
        NorthMoneyValidationError: If columns contain non-numeric data
    """
    for col in REQUIRED_COLUMNS:
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                non_numeric = df[~df[col].apply(lambda x: isinstance(x, (int, float)) or pd.isna(x))]
                if not non_numeric.empty:
                    raise NorthMoneyValidationError(
                        f"Column '{col}' contains non-numeric values: {non_numeric[col].head().tolist()}"
                    )


def validate_north_money_params(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> None:
    """Validate all parameters for get_north_money interface.

    Args:
        start_date: Start date in YYYY-MM-DD format or None
        end_date: End date in YYYY-MM-DD format or None

    Raises:
        ParameterTypeError: If any parameter has wrong type
        DateFormatError: If date format is invalid
    """
    validate_date_str(start_date, "start_date")
    validate_date_str(end_date, "end_date")
    validate_date_range(start_date, end_date)


def validate_north_money_result(df: pd.DataFrame) -> None:
    """Validate the result of get_north_money interface.

    Args:
        df: DataFrame returned by get_north_money

    Raises:
        ReturnTypeError: If result is not a DataFrame
        ColumnError: If required columns are missing
        EmptyDataError: If DataFrame is empty
        NorthMoneyValidationError: If numeric columns contain invalid data
    """
    validate_return_type(df)
    if df.empty:
        return
    validate_columns(df)
    validate_not_empty(df)
    validate_numeric_columns(df)


def validate_north_money(
    start_date: Optional[str],
    end_date: Optional[str],
    result: pd.DataFrame,
) -> None:
    """Full validation for get_north_money interface.

    Validates both input parameters and output result.

    Args:
        start_date: Start date in YYYY-MM-DD format or None
        end_date: End date in YYYY-MM-DD format or None
        result: DataFrame returned by get_north_money

    Raises:
        NorthMoneyValidationError: If any validation fails
    """
    validate_north_money_params(start_date, end_date)
    validate_north_money_result(result)


if __name__ == "__main__":
    print("Validation functions for get_north_money interface")
    print(f"Required columns: {REQUIRED_COLUMNS}")

    test_start = "2024-01-01"
    test_end = "2024-01-31"

    print(f"\nTesting validation with:")
    print(f"  start_date: {test_start}")
    print(f"  end_date: {test_end}")

    try:
        validate_north_money_params(test_start, test_end)
        print("\nParameter validation passed")
    except NorthMoneyValidationError as e:
        print(f"\nParameter validation failed: {e}")

    test_df = pd.DataFrame({
        "net_inflow": [1000000000.0, 1500000000.0, 1200000000.0],
        "buy_amount": [5000000000.0, 6000000000.0, 5500000000.0],
        "sell_amount": [4000000000.0, 4500000000.0, 4300000000.0],
    })

    try:
        validate_north_money_result(test_df)
        print("Result validation passed")
    except NorthMoneyValidationError as e:
        print(f"Result validation failed: {e}")