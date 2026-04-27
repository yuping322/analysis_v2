"""get_financial 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 股票代码格式验证 (6位数字)
- 报表类型验证 (income/balance/cashflow)
- 周期类型验证 (quarterly/annual/ttm)
- 返回类型检查 (pd.DataFrame)
- 必需列检查
- NaN/空数据处理
"""

from .validator import (
    validate_symbol,
    validate_table,
    validate_period,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_get_financial_params,
    validate_get_financial_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    GetFinancialValidationError,
    StockCodeFormatError,
    TableTypeError,
    PeriodTypeError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    VALID_TABLE_TYPES,
    VALID_PERIOD_TYPES,
)

__all__ = [
    "validate_symbol",
    "validate_table",
    "validate_period",
    "validate_return_type",
    "validate_required_columns",
    "validate_not_all_nan",
    "validate_get_financial_params",
    "validate_get_financial_result",
    "validate_params",
    "validate_result",
    "validate_params_and_result",
    "GetFinancialValidationError",
    "StockCodeFormatError",
    "TableTypeError",
    "PeriodTypeError",
    "ReturnTypeError",
    "RequiredColumnsError",
    "EmptyDataError",
    "VALID_TABLE_TYPES",
    "VALID_PERIOD_TYPES",
]