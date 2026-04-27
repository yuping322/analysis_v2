"""get_index_components 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 日期格式验证 (YYYY-MM-DD)
- 指数代码格式验证 (6位数字)
- 返回类型检查 (List[str])
"""

from .validator import (
    validate_index_symbol,
    validate_date,
    validate_return_type,
    validate_get_index_components_params,
    validate_get_index_components_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    IndexComponentsValidationError,
    IndexCodeFormatError,
    DateFormatError,
    ReturnTypeError,
    DATE_PATTERN,
    INDEX_CODE_PATTERN,
)

__all__ = [
    "validate_index_symbol",
    "validate_date",
    "validate_return_type",
    "validate_get_index_components_params",
    "validate_get_index_components_result",
    "validate_params",
    "validate_result",
    "validate_params_and_result",
    "IndexComponentsValidationError",
    "IndexCodeFormatError",
    "DateFormatError",
    "ReturnTypeError",
    "DATE_PATTERN",
    "INDEX_CODE_PATTERN",
]