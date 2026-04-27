"""get_stock_daily_batch 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 日期格式验证 (YYYY-MM-DD)
- 枚举值验证 (adjust)
- 股票代码列表格式验证
- 数值范围验证 (count > 0, start_date <= end_date)
- 返回类型检查 (Dict[str, pd.DataFrame])
- 每个股票的必需列检查
- NaN/空数据处理
"""

from ..._shared import (
    validate_symbol,
    validate_date,
    validate_date_range,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_index_is_datetime,
    StockCodeFormatError,
    DateFormatError,
    DateRangeError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    DATE_PATTERN,
)

from ..get_stock_daily import (
    validate_adjust,
    validate_count,
    AdjustTypeError,
    CountValueError,
    VALID_ADJUST_TYPES,
)

from .validator import (
    validate_symbols,
    validate_return_dict,
    validate_return_dict_item,
    validate_return_dict_all_items,
    validate_get_stock_daily_batch_params,
    validate_get_stock_daily_batch_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    SymbolsTypeError,
    SymbolsEmptyError,
    SymbolsItemError,
    ReturnDictTypeError,
    ReturnDictItemError,
    StockDailyValidationError,
    REQUIRED_COLUMNS,
)

__all__ = [
    "validate_symbols",
    "validate_symbol",
    "validate_date",
    "validate_adjust",
    "validate_count",
    "validate_date_range",
    "validate_return_dict",
    "validate_return_dict_item",
    "validate_return_dict_all_items",
    "validate_get_stock_daily_batch_params",
    "validate_get_stock_daily_batch_result",
    "validate_params",
    "validate_result",
    "validate_params_and_result",
    "validate_return_type",
    "validate_required_columns",
    "validate_not_all_nan",
    "validate_index_is_datetime",
    "SymbolsTypeError",
    "SymbolsEmptyError",
    "SymbolsItemError",
    "ReturnDictTypeError",
    "ReturnDictItemError",
    "StockDailyValidationError",
    "StockCodeFormatError",
    "DateFormatError",
    "AdjustTypeError",
    "CountValueError",
    "DateRangeError",
    "ReturnTypeError",
    "RequiredColumnsError",
    "EmptyDataError",
    "REQUIRED_COLUMNS",
    "DATE_PATTERN",
    "VALID_ADJUST_TYPES",
]