"""get_valuation_batch 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 股票代码列表验证
- 返回类型检查 (Dict[str, pd.DataFrame])
- 必需列检查
- NaN/空数据处理
"""

from .validator import (
    validate_symbols,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_get_valuation_batch_params,
    validate_get_valuation_batch_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    GetValuationBatchValidationError,
    SymbolsFormatError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    REQUIRED_COLUMNS,
)

__all__ = [
    "validate_symbols",
    "validate_return_type",
    "validate_required_columns",
    "validate_not_all_nan",
    "validate_get_valuation_batch_params",
    "validate_get_valuation_batch_result",
    "validate_params",
    "validate_result",
    "validate_params_and_result",
    "GetValuationBatchValidationError",
    "SymbolsFormatError",
    "ReturnTypeError",
    "RequiredColumnsError",
    "EmptyDataError",
    "REQUIRED_COLUMNS",
]