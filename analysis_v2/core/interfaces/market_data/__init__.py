"""Market data interfaces."""
from __future__ import annotations

from .get_call_auction import (
    CallAuctionValidationError,
    validate_call_auction_params,
    validate_call_auction_result,
)
from .get_call_auction import (
    validate_params as validate_get_call_auction_params,
)
from .get_call_auction import (
    validate_params_and_result as validate_get_call_auction_params_and_result,
)
from .get_call_auction import (
    validate_result as validate_get_call_auction_result,
)
from .get_index_components import (
    IndexComponentsValidationError,
    validate_get_index_components_params,
    validate_get_index_components_params_and_result,
    validate_get_index_components_result,
)
from .get_index_daily import (
    CountValueError as IndexCountValueError,
)
from .get_index_daily import (
    IndexDailyValidationError,
    validate_get_index_daily_params,
    validate_get_index_daily_params_and_result,
    validate_get_index_daily_result,
)
from .get_industry_classification import (
    IndustryClassificationValidationError,
    validate_get_industry_classification_params,
    validate_get_industry_classification_params_and_result,
    validate_get_industry_classification_result,
)
from .get_industry_daily import (
    IndustryDailyValidationError,
    validate_get_industry_daily_params,
    validate_get_industry_daily_params_and_result,
    validate_get_industry_daily_result,
)
from .get_industry_list import (
    IndustryListValidationError,
    LevelError,
    validate_get_industry_list_params,
    validate_get_industry_list_params_and_result,
    validate_get_industry_list_result,
)
from .get_stock_daily import (
    AdjustTypeError,
    CountValueError,
    StockDailyValidationError,
    validate_get_stock_daily_params,
    validate_get_stock_daily_params_and_result,
    validate_get_stock_daily_result,
)
from .get_stock_daily_batch import (
    ReturnDictItemError,
    ReturnDictTypeError,
    StockDailyBatchValidationError,
    SymbolsEmptyError,
    SymbolsItemError,
    SymbolsTypeError,
    validate_get_stock_daily_batch_params,
    validate_get_stock_daily_batch_params_and_result,
    validate_get_stock_daily_batch_result,
)
from .get_stock_minute import (
    ColumnError,
    EmptyDataError,
    FrequencyError,
    ParameterTypeError,
    StockCodeError,
    StockMinuteValidationError,
    validate_stock_minute_params,
    validate_stock_minute_result,
)
from .get_stock_minute import (
    validate_params as validate_get_stock_minute_params,
)
from .get_stock_minute import (
    validate_params_and_result as validate_get_stock_minute_params_and_result,
)
from .get_stock_minute import (
    validate_result as validate_get_stock_minute_result,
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
