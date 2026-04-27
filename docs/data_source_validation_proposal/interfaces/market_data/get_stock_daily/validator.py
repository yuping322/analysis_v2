"""get_stock_daily 接口校验器

校验规则：
- symbol: 支持多种格式 (600519, sh600519, 600519.SH, 600519.XSHG, 1.600519)
- start_date/end_date: YYYY-MM-DD 格式，可为 None
- count: 正整数，与 start_date/end_date 互斥
- adjust: 枚举值 (qfq, hfq, none)，默认 qfq

返回校验：
- 必须返回 pd.DataFrame
- index 必须为 DatetimeIndex
- 必需列: open, high, low, close
- 可选列: volume, amount, turnover_rate
- 核心列不能全部为 NaN
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from common import (
    DEFAULT_ADJUST,
    REQUIRED_COLUMNS_MARKET,
    VALID_ADJUST_TYPES,
    ParameterConstraintError,
    ParameterFormatError,
    ParameterTypeError,
    ParameterValueError,
    ReturnStructureError,
    ReturnTypeError,
    StockCodeParseResult,
    normalize_stock_code,
    parse_stock_code,
    validate_count,
    validate_date_format,
    validate_date_range,
    validate_dataframe_type,
    validate_enum,
    validate_index_type,
    validate_mutually_exclusive,
    validate_not_all_nan,
    validate_required_columns,
)
from common.constants import ALL_COLUMNS_MARKET, MAX_COUNT


def validate_params(
    symbol: Any,
    start_date: Any = None,
    end_date: Any = None,
    count: Any = None,
    adjust: Any = DEFAULT_ADJUST,
) -> Dict[str, Any]:
    """验证 get_stock_daily 接口参数

    Args:
        symbol: 股票代码，支持多种格式
        start_date: 开始日期，YYYY-MM-DD 格式
        end_date: 结束日期，YYYY-MM-DD 格式
        count: 获取最近 count 个交易日数据，与 start_date/end_date 互斥
        adjust: 复权类型，qfq/hfq/none

    Returns:
        验证后的参数字典

    Raises:
        ParameterTypeError: 参数类型错误
        ParameterFormatError: 参数格式错误
        ParameterValueError: 参数值超出范围
        ParameterConstraintError: 参数约束冲突

    Supported Symbol Formats:
        纯数字:           "600519", "000001"
        Sina格式:         "sh600519", "sz000001", "bj8xxxxx"
        大写后缀:         "600519.SH", "000001.SZ"
        标准后缀:         "600519.XSHG", "000001.XSHE"
        东方财富格式:     "1.600519", "0.000001"

    Examples:
        >>> params = validate_params("600519", "2024-01-01", "2024-12-31")
        >>> params["symbol"]
        '600519'
        >>> params["adjust"]
        'qfq'
    """
    validated_symbol, validated_exchange = parse_symbol(symbol)

    validated_start_date = validate_date_format(start_date, "start_date")
    validated_end_date = validate_date_format(end_date, "end_date")

    validate_date_range(validated_start_date, validated_end_date)

    validated_count = validate_count(count)

    if validated_count is not None and (validated_start_date is not None or validated_end_date is not None):
        raise ParameterConstraintError(
            message="count 参数与 start_date/end_date 互斥，不能同时指定",
            conflicting_params=["count", "start_date/end_date"]
        )

    validated_adjust = validate_enum(
        adjust,
        VALID_ADJUST_TYPES,
        "adjust",
        default_value=DEFAULT_ADJUST
    )

    return {
        "symbol": validated_symbol,
        "exchange": validated_exchange,
        "start_date": validated_start_date,
        "end_date": validated_end_date,
        "count": validated_count,
        "adjust": validated_adjust,
    }


def parse_symbol(symbol: Any) -> Tuple[str, str]:
    """解析股票代码

    支持多种格式，返回 (code, exchange) 元组。

    Args:
        symbol: 股票代码

    Returns:
        Tuple[str, str]: (6位代码, 交易所后缀)

    Raises:
        ParameterTypeError: symbol 不是字符串
        ParameterFormatError: 格式无法识别
        ParameterValueError: 值非法

    Supported Formats:
        纯数字 600519 → (600519, .XSHG)  # 6开头推断为上海
        纯数字 000001 → (000001, .XSHE)  # 0开头推断为深圳
        sh600519 → (600519, .XSHG)
        sz000001 → (000001, .XSHE)
        600519.SH → (600519, .XSHG)
        600519.XSHG → (600519, .XSHG)
        1.600519 → (600519, .XSHG)  # 东方财富格式，市场码1=上海
    """
    result: StockCodeParseResult = parse_stock_code(symbol)
    return result.code, result.exchange


def validate_result(result: Any) -> pd.DataFrame:
    """验证 get_stock_daily 接口返回结果

    Args:
        result: 接口返回结果

    Returns:
        验证通过的 DataFrame

    Raises:
        ReturnTypeError: 返回类型错误
        ReturnStructureError: 数据结构错误

    Data Quality Rules:
        1. 空 DataFrame 可接受（数据源无数据）
        2. 必需列 open, high, low, close 不能缺失
        3. 可选列 volume, amount, turnover_rate 可能缺失
        4. index 必须为 DatetimeIndex
        5. 核心列不能全部为 NaN

    Examples:
        >>> df = pd.DataFrame({
        ...     "open": [1.0, 2.0],
        ...     "high": [2.0, 3.0],
        ...     "low": [0.5, 1.5],
        ...     "close": [1.5, 2.5],
        ...     "volume": [1000.0, 2000.0],
        ...     "amount": [10000.0, 20000.0],
        ... }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))
        >>> validate_result(df)  # 验证通过
    """
    df = validate_dataframe_type(result, "pd.DataFrame")

    if df.empty:
        return df  # 空 DataFrame 可接受

    validate_required_columns(df, REQUIRED_COLUMNS_MARKET, "result")

    validate_index_type(df, pd.DatetimeIndex, "result")

    numeric_columns = list(REQUIRED_COLUMNS_MARKET)
    for col in ["volume", "amount"]:
        if col in df.columns:
            numeric_columns.append(col)

    if numeric_columns:
        validate_not_all_nan(df, numeric_columns, allow_empty=True)

    return df


def validate_result_with_ranges(result: Any) -> pd.DataFrame:
    """验证返回结果并检查数值范围

    Args:
        result: 接口返回结果

    Returns:
        验证通过的 DataFrame

    Raises:
        ReturnTypeError: 返回类型错误
        ReturnStructureError: 数据结构错误
        ReturnValueError: 数值超出范围

    Value Ranges:
        - open, high, low, close: >= 0
        - volume, amount: >= 0
        - turnover_rate: 0 <= x <= 100 (百分比)
    """
    df = validate_result(result)

    if df.empty:
        return df

    column_ranges = {
        "open": (0.0, None),
        "high": (0.0, None),
        "low": (0.0, None),
        "close": (0.0, None),
        "volume": (0.0, None),
        "amount": (0.0, None),
    }

    if "turnover_rate" in df.columns:
        column_ranges["turnover_rate"] = (0.0, 100.0)

    from common import validate_dataframe_values
    validate_dataframe_values(df, column_ranges, allow_nan=True)

    return df


def validate_params_and_result(
    symbol: Any,
    start_date: Any = None,
    end_date: Any = None,
    count: Any = None,
    adjust: Any = DEFAULT_ADJUST,
    result: Any = None,
) -> Dict[str, Any]:
    """完整校验：验证参数和返回结果

    Args:
        symbol: 股票代码
        start_date: 开始日期
        end_date: 结束日期
        count: 数据条数
        adjust: 复权类型
        result: 返回结果

    Returns:
        验证后的参数字典（包含validated_result）

    Raises:
        任何校验失败都会抛出对应异常
    """
    params = validate_params(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        count=count,
        adjust=adjust,
    )

    if result is not None:
        params["validated_result"] = validate_result(result)
    else:
        params["validated_result"] = None

    return params