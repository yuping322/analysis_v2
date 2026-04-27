"""Validation module for get_call_auction interface.

Provides comprehensive validation for call auction data including:
- Parameter type checking
- Date format validation (YYYY-MM-DD)
- Stock code format validation
- Return type checking (pd.DataFrame)
- Required columns checking (price, volume, amount, bid_volume, ask_volume)
- NaN/empty handling
"""

from .validator import (
    validate_symbol,
    validate_date,
    validate_return_type,
    validate_columns,
    validate_not_empty,
    validate_numeric_columns,
    validate_call_auction_params,
    validate_call_auction_result,
    validate_call_auction,
    validate_params,
    validate_result,
    validate_params_and_result,
    CallAuctionValidationError,
    ParameterTypeError,
    DateFormatError,
    StockCodeError,
    ReturnTypeError,
    ColumnError,
    EmptyDataError,
    STOCK_CODE_PATTERN,
    DATE_PATTERN,
    REQUIRED_COLUMNS,
    NUMERIC_COLUMNS,
)

__all__ = [
    "validate_symbol",
    "validate_date",
    "validate_return_type",
    "validate_columns",
    "validate_not_empty",
    "validate_numeric_columns",
    "validate_call_auction_params",
    "validate_call_auction_result",
    "validate_call_auction",
    "validate_params",
    "validate_result",
    "validate_params_and_result",
    "CallAuctionValidationError",
    "ParameterTypeError",
    "DateFormatError",
    "StockCodeError",
    "ReturnTypeError",
    "ColumnError",
    "EmptyDataError",
    "STOCK_CODE_PATTERN",
    "DATE_PATTERN",
    "REQUIRED_COLUMNS",
    "NUMERIC_COLUMNS",
]
