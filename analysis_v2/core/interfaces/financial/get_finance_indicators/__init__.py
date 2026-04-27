"""get_finance_indicators 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 日期格式验证 (YYYY-MM-DD)
- 股票代码格式验证 (6位数字)
- 日期范围验证 (start_date <= end_date)
- 返回类型检查 (pd.DataFrame)
- 必需列检查
- NaN/空数据处理

必需列：roe, roa, gross_profit_margin, net_profit_margin, debt_to_asset,
       current_ratio, quick_ratio, asset_turnover, inventory_turnover, receivables_turnover
"""

from .validator import (
    validate_symbol,
    validate_date,
    validate_date_range,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_index_is_datetime,
    validate_get_finance_indicators_params,
    validate_get_finance_indicators_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    GetFinanceIndicatorsValidationError,
    StockCodeFormatError,
    DateFormatError,
    DateRangeError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    REQUIRED_COLUMNS,
    DATE_PATTERN,
    STOCK_CODE_PATTERN,
)

__all__ = [
    "validate_symbol",
    "validate_date",
    "validate_date_range",
    "validate_return_type",
    "validate_required_columns",
    "validate_not_all_nan",
    "validate_index_is_datetime",
    "validate_get_finance_indicators_params",
    "validate_get_finance_indicators_result",
    "validate_params",
    "validate_result",
    "validate_params_and_result",
    "GetFinanceIndicatorsValidationError",
    "StockCodeFormatError",
    "DateFormatError",
    "DateRangeError",
    "ReturnTypeError",
    "RequiredColumnsError",
    "EmptyDataError",
    "REQUIRED_COLUMNS",
    "DATE_PATTERN",
    "STOCK_CODE_PATTERN",
]