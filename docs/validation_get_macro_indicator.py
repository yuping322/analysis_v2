"""
Validation module for get_macro_indicator interface.

Parameters:
    - indicator_type: Required. Type of macro indicator (e.g., "shibor", "cpi", "ppi", "pmi")
    - start_date: Optional. Start date in YYYY-MM-DD format
    - end_date: Optional. End date in YYYY-MM-DD format

Return type: pd.DataFrame
Required columns: Varies by indicator_type (dynamic validation)

Value ranges:
    - Values should be non-NaN for most indicators
    - Some indicators (like shibor) may have None/null values for certain tenures
"""

import pandas as pd
from typing import Optional, Set, List
import re


class ValidationError(Exception):
    """Custom validation error with specific message."""
    pass


VALID_MACRO_INDICATOR_TYPES: Set[str] = {
    "shibor",
    "shibor_lpr",
    "cpi",
    "ppi",
    "pmi",
    "gdp",
    "consumer_sentiment",
    "industrial_added_value",
    "fixed_asset_investment",
    "retail_sales",
    "trade_balance",
    "foreign_reserve",
    "m2",
    "存款准备金率",
    "逆回购",
}


def validate_indicator_type(indicator_type: str) -> None:
    """
    Validate macro indicator type.

    Args:
        indicator_type: Type of macro economic indicator

    Raises:
        ValidationError: If indicator_type is invalid
    """
    if not isinstance(indicator_type, str):
        raise ValidationError(f"indicator_type must be a string, got {type(indicator_type).__name__}")

    if not indicator_type:
        raise ValidationError("indicator_type cannot be empty")

    if indicator_type not in VALID_MACRO_INDICATOR_TYPES:
        raise ValidationError(
            f"Invalid indicator_type: '{indicator_type}'. "
            f"Valid types: {sorted(VALID_MACRO_INDICATOR_TYPES)}"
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


COLUMNS_BY_INDICATOR: dict = {
    "shibor": ["date", "tenor", "shibor"],
    "shibor_lpr": ["date", "loan_type", "rate"],
    "cpi": ["date", "cpi_yoy", "cpi_chain"],
    "ppi": ["date", "ppi_yoy", "ppi_chain"],
    "pmi": ["date", "pmi_manufacturing", "pmi_services"],
    "gdp": ["date", "gdp_yoy", "gdp_quarterly"],
}


def validate_macro_indicator_result(df: Optional[pd.DataFrame], indicator_type: str) -> pd.DataFrame:
    """
    Validate the return value of get_macro_indicator.

    Args:
        df: DataFrame returned from get_macro_indicator
        indicator_type: Type of indicator for column validation

    Returns:
        Validated DataFrame

    Raises:
        ValidationError: If DataFrame structure is invalid
    """
    if df is None:
        raise ValidationError("get_macro_indicator returned None, expected DataFrame")

    if not isinstance(df, pd.DataFrame):
        raise ValidationError(
            f"get_macro_indicator must return pd.DataFrame, got {type(df).__name__}"
        )

    if df.empty:
        raise ValidationError("get_macro_indicator returned empty DataFrame")

    if indicator_type in COLUMNS_BY_INDICATOR:
        required_columns = COLUMNS_BY_INDICATOR[indicator_type]
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValidationError(
                f"get_macro_indicator({indicator_type}) returned DataFrame with missing columns: {missing_columns}. "
                f"Expected columns: {required_columns}"
            )

    if not isinstance(df.index, pd.DatetimeIndex):
        if 'date' in df.columns:
            try:
                pd.to_datetime(df['date'])
            except Exception as e:
                raise ValidationError(
                    f"get_macro_indicator returned DataFrame with invalid date column: {e}"
                )

    nan_columns = []
    for col in df.columns:
        if col == 'date':
            continue
        if df[col].isnull().all():
            nan_columns.append(col)

    if nan_columns:
        raise ValidationError(
            f"get_macro_indicator returned DataFrame with all NaN values in columns: {nan_columns}"
        )

    return df


def validate_get_macro_indicator_inputs(
    indicator_type: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> None:
    """
    Validate all inputs for get_macro_indicator interface.

    Args:
        indicator_type: Type of macro indicator (e.g., "shibor", "cpi", "ppi", "pmi")
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format

    Raises:
        ValidationError: If any input is invalid
    """
    validate_indicator_type(indicator_type)
    validate_date_format(start_date, "start_date")
    validate_date_format(end_date, "end_date")

    if start_date and end_date and start_date > end_date:
        raise ValidationError(
            f"start_date '{start_date}' cannot be greater than end_date '{end_date}'"
        )


def validate_get_macro_indicator(
    indicator_type: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> pd.DataFrame:
    """
    Complete validation for get_macro_indicator interface.

    Args:
        indicator_type: Type of macro indicator (e.g., "shibor", "cpi", "ppi", "pmi")
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format

    Returns:
        Validated DataFrame

    Raises:
        ValidationError: If any input or output is invalid
    """
    validate_get_macro_indicator_inputs(indicator_type, start_date, end_date)


if __name__ == "__main__":
    print("Validation module for get_macro_indicator")
    print("Usage: from validation_get_macro_indicator import validate_get_macro_indicator")
    print(f"Valid indicator types: {sorted(VALID_MACRO_INDICATOR_TYPES)}")
