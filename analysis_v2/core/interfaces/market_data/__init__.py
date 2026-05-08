"""Market data interfaces."""
from __future__ import annotations


from .get_stock_daily import (
    validate_get_stock_daily_params,
    validate_get_stock_daily_result,
    validate_get_stock_daily_params_and_result,
    StockDailyValidationError,
    AdjustTypeError,
    CountValueError,
)
from .get_stock_daily_batch import (
    validate_get_stock_daily_batch_params,
    validate_get_stock_daily_batch_result,
    validate_get_stock_daily_batch_params_and_result,
    StockDailyBatchValidationError,
    SymbolsTypeError,
    SymbolsEmptyError,
    SymbolsItemError,
    ReturnDictTypeError,
    ReturnDictItemError,
)
from .get_stock_minute import (
    validate_stock_minute_params,
    validate_stock_minute_result,
    validate_params as validate_get_stock_minute_params,
    validate_result as validate_get_stock_minute_result,
    validate_params_and_result as validate_get_stock_minute_params_and_result,
    StockMinuteValidationError,
    ParameterTypeError,
    FrequencyError,
    StockCodeError,
    ColumnError,
    EmptyDataError,
)
from .get_call_auction import (
    validate_call_auction_params,
    validate_call_auction_result,
    validate_params as validate_get_call_auction_params,
    validate_result as validate_get_call_auction_result,
    validate_params_and_result as validate_get_call_auction_params_and_result,
    CallAuctionValidationError,
)
from .get_index_daily import (
    validate_get_index_daily_params,
    validate_get_index_daily_result,
    validate_get_index_daily_params_and_result,
    IndexDailyValidationError,
    CountValueError as IndexCountValueError,
)
from .get_index_components import (
    validate_get_index_components_params,
    validate_get_index_components_result,
    validate_get_index_components_params_and_result,
    IndexComponentsValidationError,
)
from .get_industry_daily import (
    validate_get_industry_daily_params,
    validate_get_industry_daily_result,
    validate_get_industry_daily_params_and_result,
    IndustryDailyValidationError,
)
from .get_industry_list import (
    validate_get_industry_list_params,
    validate_get_industry_list_result,
    validate_get_industry_list_params_and_result,
    IndustryListValidationError,
    LevelError,
)
from .get_industry_classification import (
    validate_get_industry_classification_params,
    validate_get_industry_classification_result,
    validate_get_industry_classification_params_and_result,
    IndustryClassificationValidationError,
)

__all__ = [
    "validate_get_stock_daily_params",
    "validate_get_stock_daily_result",
    "validate_get_stock_daily_params_and_result",
    "validate_get_stock_daily_batch_params",
    "validate_get_stock_daily_batch_result",
    "validate_get_stock_daily_batch_params_and_result",
    "validate_get_stock_minute_params",
    "validate_get_stock_minute_result",
    "validate_get_stock_minute_params_and_result",
    "validate_get_call_auction_params",
    "validate_get_call_auction_result",
    "validate_get_call_auction_params_and_result",
    "validate_get_index_daily_params",
    "validate_get_index_daily_result",
    "validate_get_index_daily_params_and_result",
    "validate_get_index_components_params",
    "validate_get_index_components_result",
    "validate_get_index_components_params_and_result",
    "validate_get_industry_daily_params",
    "validate_get_industry_daily_result",
    "validate_get_industry_daily_params_and_result",
    "validate_get_industry_list_params",
    "validate_get_industry_list_result",
    "validate_get_industry_list_params_and_result",
    "validate_get_industry_classification_params",
    "validate_get_industry_classification_result",
    "validate_get_industry_classification_params_and_result",
    # Exceptions
    "StockDailyValidationError",
    "AdjustTypeError",
    "CountValueError",
    "StockDailyBatchValidationError",
    "SymbolsTypeError",
    "SymbolsEmptyError",
    "SymbolsItemError",
    "ReturnDictTypeError",
    "ReturnDictItemError",
    "StockMinuteValidationError",
    "ParameterTypeError",
    "FrequencyError",
    "StockCodeError",
    "ColumnError",
    "EmptyDataError",
    "CallAuctionValidationError",
    "IndexDailyValidationError",
    "IndexCountValueError",
    "IndexComponentsValidationError",
    "IndustryDailyValidationError",
    "IndustryListValidationError",
    "LevelError",
    "IndustryClassificationValidationError",
]
