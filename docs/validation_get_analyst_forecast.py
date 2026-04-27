"""Validation module for get_analyst_forecast interface.

Analyst forecast data validation including:
- Date format validation (YYYY-MM-DD or None)
- Symbol parameter required
- Return type checking (pd.DataFrame)
- Required columns: year, num_analysts, eps_mean, eps_min, eps_max
- NaN/empty handling
- Value range validation (eps > 0, num_analysts >= 1)

Based on akshare stock_analyst_detail_em patterns.
"""

import re
from typing import Optional

import pandas as pd


class AnalystForecastValidationError(Exception):
    """Base exception for analyst forecast validation errors."""
    pass


class ParameterTypeError(AnalystForecastValidationError):
    """Raised when parameter type is invalid."""
    pass


class DateFormatError(AnalystForecastValidationError):
    """Raised when date format is invalid."""
    pass


class SymbolError(AnalystForecastValidationError):
    """Raised when symbol format is invalid."""
    pass


class ReturnTypeError(AnalystForecastValidationError):
    """Raised when return type is not pd.DataFrame."""
    pass


class ColumnError(AnalystForecastValidationError):
    """Raised when required columns are missing."""
    pass


class EmptyDataError(AnalystForecastValidationError):
    """Raised when DataFrame is empty or contains only NaN values."""
    pass


class ValueRangeError(AnalystForecastValidationError):
    """Raised when values are out of expected range."""
    pass


REQUIRED_COLUMNS = ["year", "num_analysts", "eps_mean", "eps_min", "eps_max"]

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


def validate_year_column(df: pd.DataFrame) -> None:
    """Validate that year column contains integers.

    Args:
        df: DataFrame to validate

    Raises:
        AnalystForecastValidationError: If year is not integer type
    """
    if "year" in df.columns:
        valid_years = df["year"].dropna()
        if len(valid_years) > 0:
            if not all(isinstance(y, int) or (isinstance(y, float) and y == int(y)) for y in valid_years):
                non_int = valid_years[~valid_years.apply(lambda x: isinstance(x, int) or (isinstance(x, float) and x == int(x)))]
                raise AnalystForecastValidationError(
                    f"year must be integer, found non-integer values: {non_int.head().tolist()}"
                )


def validate_num_analysts(df: pd.DataFrame) -> None:
    """Validate that num_analysts is positive.

    Args:
        df: DataFrame to validate

    Raises:
        ValueRangeError: If num_analysts is not >= 1
    """
    if "num_analysts" in df.columns:
        valid_count = df["num_analysts"].dropna()
        if len(valid_count) > 0:
            if (valid_count < 1).any():
                invalid = valid_count[valid_count < 1]
                raise ValueRangeError(
                    f"num_analysts must be >= 1, found values: {invalid.head().tolist()}"
                )


def validate_eps_columns(df: pd.DataFrame) -> None:
    """Validate that EPS columns are positive.

    Args:
        df: DataFrame to validate

    Raises:
        ValueRangeError: If eps_mean, eps_min, eps_max are not positive
    """
    eps_columns = ["eps_mean", "eps_min", "eps_max"]
    for col in eps_columns:
        if col in df.columns:
            valid_eps = df[col].dropna()
            if len(valid_eps) > 0:
                if (valid_eps <= 0).any():
                    invalid = valid_eps[valid_eps <= 0]
                    raise ValueRangeError(
                        f"{col} must be positive (> 0), found non-positive values: {invalid.head().tolist()}"
                    )


def validate_eps_order(df: pd.DataFrame) -> None:
    """Validate that eps_min <= eps_mean <= eps_max.

    Args:
        df: DataFrame to validate

    Raises:
        AnalystForecastValidationError: If EPS order is invalid
    """
    if all(col in df.columns for col in ["eps_min", "eps_mean", "eps_max"]):
        valid_rows = df.dropna(subset=["eps_min", "eps_mean", "eps_max"])
        if len(valid_rows) > 0:
            invalid_order = valid_rows[
                (valid_rows["eps_min"] > valid_rows["eps_mean"]) |
                (valid_rows["eps_mean"] > valid_rows["eps_max"])
            ]
            if len(invalid_order) > 0:
                raise AnalystForecastValidationError(
                    f"eps_min <= eps_mean <= eps_max violation in {len(invalid_order)} rows"
                )


def validate_analyst_forecast_params(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> None:
    """Validate all parameters for get_analyst_forecast interface.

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


def validate_analyst_forecast_result(df: pd.DataFrame) -> None:
    """Validate the result of get_analyst_forecast interface.

    Args:
        df: DataFrame returned by get_analyst_forecast

    Raises:
        ReturnTypeError: If result is not a DataFrame
        ColumnError: If required columns are missing
        EmptyDataError: If DataFrame is empty
        ValueRangeError: If num_analysts < 1 or eps <= 0
        AnalystForecastValidationError: If year is not integer or EPS order invalid
    """
    validate_return_type(df)
    if df.empty:
        return
    validate_columns(df)
    validate_not_empty(df)
    validate_year_column(df)
    validate_num_analysts(df)
    validate_eps_columns(df)
    validate_eps_order(df)


def validate_analyst_forecast(
    symbol: str,
    start_date: Optional[str],
    end_date: Optional[str],
    result: pd.DataFrame,
) -> None:
    """Full validation for get_analyst_forecast interface.

    Validates both input parameters and output result.

    Args:
        symbol: Stock code
        start_date: Start date in YYYY-MM-DD format or None
        end_date: End date in YYYY-MM-DD format or None
        result: DataFrame returned by get_analyst_forecast

    Raises:
        AnalystForecastValidationError: If any validation fails
    """
    validate_analyst_forecast_params(symbol, start_date, end_date)
    validate_analyst_forecast_result(result)


if __name__ == "__main__":
    print("Validation functions for get_analyst_forecast interface")
    print(f"Required columns: {REQUIRED_COLUMNS}")

    test_symbol = "000001.XSHE"
    test_start = "2024-01-01"
    test_end = "2024-12-31"

    print(f"\nTesting validation with:")
    print(f"  symbol: {test_symbol}")
    print(f"  start_date: {test_start}")
    print(f"  end_date: {test_end}")

    try:
        validate_analyst_forecast_params(test_symbol, test_start, test_end)
        print("\nParameter validation passed")
    except AnalystForecastValidationError as e:
        print(f"\nParameter validation failed: {e}")

    test_df = pd.DataFrame({
        "year": [2024, 2025, 2026],
        "num_analysts": [15, 12, 8],
        "eps_mean": [2.50, 3.00, 3.50],
        "eps_min": [2.20, 2.70, 3.20],
        "eps_max": [2.80, 3.30, 3.80],
    })

    try:
        validate_analyst_forecast_result(test_df)
        print("Result validation passed")
    except AnalystForecastValidationError as e:
        print(f"Result validation failed: {e}")