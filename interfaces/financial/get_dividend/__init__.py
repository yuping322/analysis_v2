"""get_dividend 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 股票代码格式验证 (6位数字)
- 返回类型检查 (pd.DataFrame)
- 必需列检查
- NaN/空数据处理

必需列：cash_dividend, stock_dividend, stock_split, ex_date
"""

from .validator import (
    validate_symbol,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_get_dividend_params,
    validate_get_dividend_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    GetDividendValidationError,
    StockCodeFormatError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    REQUIRED_COLUMNS,
    STOCK_CODE_PATTERN,
)

__all__ = [
    "validate_symbol",
    "validate_return_type",
    "validate_required_columns",
    "validate_not_all_nan",
    "validate_get_dividend_params",
    "validate_get_dividend_result",
    "validate_params",
    "validate_result",
    "validate_params_and_result",
    "GetDividendValidationError",
    "StockCodeFormatError",
    "ReturnTypeError",
    "RequiredColumnsError",
    "EmptyDataError",
    "REQUIRED_COLUMNS",
    "STOCK_CODE_PATTERN",
]