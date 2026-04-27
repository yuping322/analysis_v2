"""get_index_valuation 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 指数代码格式验证
- 返回类型检查 (pd.DataFrame)
- 必需列检查
- NaN/空数据处理

必需列：pe, pb
"""

from .validator import (
    validate_index_symbol,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_index_is_datetime,
    validate_get_index_valuation_params,
    validate_get_index_valuation_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    GetIndexValuationValidationError,
    IndexCodeFormatError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    REQUIRED_COLUMNS,
    INDEX_CODE_PATTERN,
)

__all__ = [
    "validate_index_symbol",
    "validate_return_type",
    "validate_required_columns",
    "validate_not_all_nan",
    "validate_index_is_datetime",
    "validate_get_index_valuation_params",
    "validate_get_index_valuation_result",
    "validate_params",
    "validate_result",
    "validate_params_and_result",
    "GetIndexValuationValidationError",
    "IndexCodeFormatError",
    "ReturnTypeError",
    "RequiredColumnsError",
    "EmptyDataError",
    "REQUIRED_COLUMNS",
    "INDEX_CODE_PATTERN",
]