"""get_stock_daily 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 日期格式验证 (YYYY-MM-DD)
- 枚举值验证 (adjust)
- 股票代码格式验证 (6位数字 + .XSHG/.XSHE)
- 数值范围验证 (count > 0, start_date <= end_date)
- 返回类型检查 (pd.DataFrame)
- 必需列检查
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
    STOCK_CODE_PATTERN,
)

from .validator import (
    validate_adjust,
    validate_count,
    validate_get_stock_daily_params,
    validate_get_stock_daily_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    StockDailyValidationError,
    AdjustTypeError,
    CountValueError,
    REQUIRED_COLUMNS,
    VALID_ADJUST_TYPES,
)

__all__ = [
    "validate_symbol",
    "validate_date",
    "validate_adjust",
    "validate_count",
    "validate_date_range",
    "validate_return_type",
    "validate_required_columns",
    "validate_not_all_nan",
    "validate_index_is_datetime",
    "validate_get_stock_daily_params",
    "validate_get_stock_daily_result",
    "validate_params",
    "validate_result",
    "validate_params_and_result",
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
    "STOCK_CODE_PATTERN",
]