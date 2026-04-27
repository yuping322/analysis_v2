"""通用校验模块

导出所有通用的校验函数和异常类，供各接口校验器使用。
"""

from .constants import (
    # 枚举值
    VALID_ADJUST_TYPES,
    VALID_MINUTE_FREQ,
    VALID_FINANCIAL_TABLE,
    VALID_REPORT_PERIOD,
    VALID_INDUSTRY_LEVEL,
    VALID_MACRO_INDICATOR_TYPES,
    # 必需列
    REQUIRED_COLUMNS_MARKET,
    REQUIRED_COLUMNS_VALUATION,
    REQUIRED_COLUMNS_FINANCE_INDICATORS,
    REQUIRED_COLUMNS_DIVIDEND,
    REQUIRED_COLUMNS_MONEY_FLOW,
    REQUIRED_COLUMNS_NORTH_MONEY,
    REQUIRED_COLUMNS_NORTH_HOLDINGS,
    REQUIRED_COLUMNS_ANALYST_FORECAST,
    REQUIRED_COLUMNS_SHAREHOLDER,
    REQUIRED_COLUMNS_MARGIN_TRADING,
    REQUIRED_COLUMNS_AH_PREMIUM,
    REQUIRED_COLUMNS_LIMIT_LIST,
    REQUIRED_COLUMNS_BOND_YIELD,
    REQUIRED_COLUMNS_MARKET_SPOT,
    REQUIRED_COLUMNS_INDUSTRY_CLASSIFICATION,
    REQUIRED_COLUMNS_CALL_AUCTION,
    REQUIRED_COLUMNS_INDEX_VALUATION,
    # 默认值
    DEFAULT_ADJUST,
    DEFAULT_MINUTE_FREQ,
    DEFAULT_INDUSTRY_LEVEL,
    DEFAULT_REPORT_PERIOD,
    # 限制
    MAX_COUNT,
    STOCK_CODE_LENGTH,
)

from .exceptions import (
    # 基础异常
    ValidationError,
    # 参数类异常
    ParameterError,
    ParameterTypeError,
    ParameterFormatError,
    ParameterValueError,
    ParameterConstraintError,
    # 返回类异常
    ReturnError,
    ReturnTypeError,
    ReturnStructureError,
    ReturnValueError,
    # 数据源异常
    DataSourceError,
    ConnectionError,
    TimeoutError,
    ApiError,
    # 便捷函数
    raise_param_type_error,
    raise_param_format_error,
    raise_param_value_error,
)

from .validators import (
    # 股票代码校验
    StockCodeParseResult,
    parse_stock_code,
    normalize_stock_code,
    validate_stock_code,
    is_valid_stock_code_format,
    validate_symbols_list,
    # 日期校验
    validate_date_format,
    validate_date_range,
    # 枚举校验
    validate_enum,
    # 数值校验
    validate_count,
    validate_range,
    # DataFrame校验
    validate_dataframe_type,
    validate_required_columns,
    validate_index_type,
    validate_not_all_nan,
    validate_dataframe_values,
    validate_mutually_exclusive,
    validate_list_elements,
)

__all__ = [
    # 常量
    "VALID_ADJUST_TYPES",
    "VALID_MINUTE_FREQ",
    "VALID_FINANCIAL_TABLE",
    "VALID_REPORT_PERIOD",
    "VALID_INDUSTRY_LEVEL",
    "VALID_MACRO_INDICATOR_TYPES",
    "REQUIRED_COLUMNS_MARKET",
    "REQUIRED_COLUMNS_VALUATION",
    "REQUIRED_COLUMNS_FINANCE_INDICATORS",
    "REQUIRED_COLUMNS_DIVIDEND",
    "REQUIRED_COLUMNS_MONEY_FLOW",
    "REQUIRED_COLUMNS_NORTH_MONEY",
    "REQUIRED_COLUMNS_NORTH_HOLDINGS",
    "REQUIRED_COLUMNS_ANALYST_FORECAST",
    "REQUIRED_COLUMNS_SHAREHOLDER",
    "REQUIRED_COLUMNS_MARGIN_TRADING",
    "REQUIRED_COLUMNS_AH_PREMIUM",
    "REQUIRED_COLUMNS_LIMIT_LIST",
    "REQUIRED_COLUMNS_BOND_YIELD",
    "REQUIRED_COLUMNS_MARKET_SPOT",
    "REQUIRED_COLUMNS_INDUSTRY_CLASSIFICATION",
    "REQUIRED_COLUMNS_CALL_AUCTION",
    "REQUIRED_COLUMNS_INDEX_VALUATION",
    "DEFAULT_ADJUST",
    "DEFAULT_MINUTE_FREQ",
    "DEFAULT_INDUSTRY_LEVEL",
    "DEFAULT_REPORT_PERIOD",
    "MAX_COUNT",
    "STOCK_CODE_LENGTH",
    # 异常
    "ValidationError",
    "ParameterError",
    "ParameterTypeError",
    "ParameterFormatError",
    "ParameterValueError",
    "ParameterConstraintError",
    "ReturnError",
    "ReturnTypeError",
    "ReturnStructureError",
    "ReturnValueError",
    "DataSourceError",
    "ConnectionError",
    "TimeoutError",
    "ApiError",
    "raise_param_type_error",
    "raise_param_format_error",
    "raise_param_value_error",
    # 校验函数
    "StockCodeParseResult",
    "parse_stock_code",
    "normalize_stock_code",
    "validate_stock_code",
    "is_valid_stock_code_format",
    "validate_symbols_list",
    "validate_date_format",
    "validate_date_range",
    "validate_enum",
    "validate_count",
    "validate_range",
    "validate_dataframe_type",
    "validate_required_columns",
    "validate_index_type",
    "validate_not_all_nan",
    "validate_dataframe_values",
    "validate_mutually_exclusive",
    "validate_list_elements",
]