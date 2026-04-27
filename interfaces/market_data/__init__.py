"""Market data interfaces.

Provides validators for market data related interfaces:
- get_stock_daily: Single stock daily K-line data
- get_stock_daily_batch: Batch stock daily K-line data
- get_stock_minute: Single stock minute-level data
- get_call_auction: Call auction data
- get_index_daily: Index daily K-line data
- get_index_components: Index component stocks
- get_industry_daily: Industry daily data
- get_industry_list: Industry list
- get_industry_classification: Industry classification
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

from .get_index_daily import (
    validate_params as validate_get_index_daily_params,
    validate_result as validate_get_index_daily_result,
    validate_params_and_result as validate_get_index_daily_params_and_result,
    IndexDailyValidationError,
)

from .get_index_components import (
    validate_params as validate_get_index_components_params,
    validate_result as validate_get_index_components_result,
    validate_params_and_result as validate_get_index_components_params_and_result,
    IndexComponentsValidationError,
)

from .get_industry_daily import (
    validate_params as validate_get_industry_daily_params,
    validate_result as validate_get_industry_daily_result,
    validate_params_and_result as validate_get_industry_daily_params_and_result,
    IndustryDailyValidationError,
)

from .get_industry_list import (
    validate_params as validate_get_industry_list_params,
    validate_result as validate_get_industry_list_result,
    validate_params_and_result as validate_get_industry_list_params_and_result,
    IndustryListValidationError,
    LevelError,
)

from .get_industry_classification import (
    validate_params as validate_get_industry_classification_params,
    validate_result as validate_get_industry_classification_result,
    validate_params_and_result as validate_get_industry_classification_params_and_result,
    IndustryClassificationValidationError,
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
    "validate_get_index_daily_params",
    "validate_get_index_daily_result",
    "validate_get_index_daily_params_and_result",
    "IndexDailyValidationError",
    "validate_get_index_components_params",
    "validate_get_index_components_result",
    "validate_get_index_components_params_and_result",
    "IndexComponentsValidationError",
    "validate_get_industry_daily_params",
    "validate_get_industry_daily_result",
    "validate_get_industry_daily_params_and_result",
    "IndustryDailyValidationError",
    "validate_get_industry_list_params",
    "validate_get_industry_list_result",
    "validate_get_industry_list_params_and_result",
    "IndustryListValidationError",
    "LevelError",
    "validate_get_industry_classification_params",
    "validate_get_industry_classification_result",
    "validate_get_industry_classification_params_and_result",
    "IndustryClassificationValidationError",
]
