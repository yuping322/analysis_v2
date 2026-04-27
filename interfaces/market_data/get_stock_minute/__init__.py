"""Validation module for get_stock_minute interface.

Provides comprehensive validation for single stock minute-level data including:
- Parameter type checking
- Date format validation (YYYY-MM-DD)
- Enum validation for freq: "1min", "5min", "15min", "30min", "60min"
- Stock code format validation
- Return type checking (pd.DataFrame)
- Required columns checking (open, high, low, close, volume, amount)
- NaN/empty handling

Based on akshare stock_zh_a_sina.py patterns.
"""

from ..._shared import (
    validate_date,
    validate_return_type,
    DateFormatError,
    ReturnTypeError,
    DATE_PATTERN,
    STOCK_CODE_PATTERN,
)

from ..._quality import check_numeric_columns

from .validator import (
    validate_symbol,
    validate_freq,
    validate_columns,
    validate_not_empty,
    validate_stock_minute_params,
    validate_stock_minute_result,
    validate_stock_minute,
    validate_params,
    validate_result,
    validate_params_and_result,
    StockMinuteValidationError,
    ParameterTypeError,
    FrequencyError,
    StockCodeError,
    ColumnError,
    EmptyDataError,
    VALID_FREQUENCIES,
    REQUIRED_COLUMNS,
    NUMERIC_COLUMNS,
)

__all__ = [
    "validate_symbol",
    "validate_date",
    "validate_freq",
    "validate_return_type",
    "validate_columns",
    "validate_not_empty",
    "check_numeric_columns",
    "validate_stock_minute_params",
    "validate_stock_minute_result",
    "validate_stock_minute",
    "validate_params",
    "validate_result",
    "validate_params_and_result",
    "StockMinuteValidationError",
    "ParameterTypeError",
    "DateFormatError",
    "FrequencyError",
    "StockCodeError",
    "ReturnTypeError",
    "ColumnError",
    "EmptyDataError",
    "VALID_FREQUENCIES",
    "STOCK_CODE_PATTERN",
    "DATE_PATTERN",
    "REQUIRED_COLUMNS",
    "NUMERIC_COLUMNS",
]