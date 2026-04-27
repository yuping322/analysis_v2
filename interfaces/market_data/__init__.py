"""Market data interfaces.

Provides validators for market data related interfaces:
- get_stock_daily: Single stock daily K-line data
- get_stock_daily_batch: Batch stock daily K-line data
- get_stock_minute: Single stock minute-level data
- get_call_auction: Call auction data
"""

from .get_stock_daily import (
    validate_params as validate_get_stock_daily_params,
    validate_result as validate_get_stock_daily_result,
    validate_params_and_result as validate_get_stock_daily_params_and_result,
    StockDailyValidationError,
    StockCodeFormatError,
    DateFormatError,
    AdjustTypeError,
    CountValueError,
    DateRangeError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
)

from .get_stock_daily_batch import (
    validate_params as validate_get_stock_daily_batch_params,
    validate_result as validate_get_stock_daily_batch_result,
    validate_params_and_result as validate_get_stock_daily_batch_params_and_result,
    SymbolsTypeError,
    SymbolsEmptyError,
    SymbolsItemError,
    ReturnDictTypeError,
    ReturnDictItemError,
)

from .get_stock_minute import (
    validate_params as validate_get_stock_minute_params,
    validate_result as validate_get_stock_minute_result,
    validate_params_and_result as validate_get_stock_minute_params_and_result,
    StockMinuteValidationError,
    ParameterTypeError,
    FrequencyError,
    StockCodeError,
    ColumnError,
)

from .get_call_auction import (
    validate_params as validate_get_call_auction_params,
    validate_result as validate_get_call_auction_result,
    validate_params_and_result as validate_get_call_auction_params_and_result,
    CallAuctionValidationError,
)

__all__ = [
    "validate_get_stock_daily_params",
    "validate_get_stock_daily_result",
    "validate_get_stock_daily_params_and_result",
    "StockDailyValidationError",
    "StockCodeFormatError",
    "DateFormatError",
    "AdjustTypeError",
    "CountValueError",
    "DateRangeError",
    "ReturnTypeError",
    "RequiredColumnsError",
    "EmptyDataError",
    "validate_get_stock_daily_batch_params",
    "validate_get_stock_daily_batch_result",
    "validate_get_stock_daily_batch_params_and_result",
    "SymbolsTypeError",
    "SymbolsEmptyError",
    "SymbolsItemError",
    "ReturnDictTypeError",
    "ReturnDictItemError",
    "validate_get_stock_minute_params",
    "validate_get_stock_minute_result",
    "validate_get_stock_minute_params_and_result",
    "StockMinuteValidationError",
    "ParameterTypeError",
    "FrequencyError",
    "StockCodeError",
    "ColumnError",
    "validate_get_call_auction_params",
    "validate_get_call_auction_result",
    "validate_get_call_auction_params_and_result",
    "CallAuctionValidationError",
]
