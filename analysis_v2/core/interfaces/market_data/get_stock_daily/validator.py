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

from typing import Optional, List, Dict, Any

import pandas as pd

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
)


class StockDailyValidationError(Exception):
    """get_stock_daily 接口验证错误"""
    pass


class AdjustTypeError(StockDailyValidationError):
    """复权类型参数错误"""
    pass


class CountValueError(StockDailyValidationError):
    """count 参数值错误"""
    pass


VALID_ADJUST_TYPES = ("qfq", "hfq", "none")

REQUIRED_COLUMNS = {"open", "high", "low", "close"}


def validate_adjust(adjust: Any) -> str:
    """验证复权类型参数

    Args:
        adjust: 复权类型

    Returns:
        验证通过的复权类型

    Raises:
        AdjustTypeError: 复权类型非法

    Examples:
        >>> validate_adjust("qfq")
        'qfq'
        >>> validate_adjust("hfq")
        'hfq'
        >>> validate_adjust("none")
        'none'
    """
    if adjust is None:
        return "qfq"

    if not isinstance(adjust, str):
        raise AdjustTypeError(f"adjust参数必须为字符串类型，实际：{type(adjust).__name__}")

    adjust = adjust.strip()

    if adjust == "":
        return "qfq"

    if adjust not in VALID_ADJUST_TYPES:
        raise AdjustTypeError(
            f"adjust参数非法：{adjust}，可选：qfq/hfq/none"
        )

    return adjust


def validate_count(count: Any) -> Optional[int]:
    """验证 count 参数

    Args:
        count: 数据条数

    Returns:
        验证通过的 count 值

    Raises:
        CountValueError: count 值非法

    Examples:
        >>> validate_count(100)
        100
        >>> validate_count(None) is None
        True
    """
    if count is None:
        return None

    if not isinstance(count, int):
        raise CountValueError(f"count参数必须为整数类型，实际：{type(count).__name__}")

    if count <= 0:
        raise CountValueError(f"count必须大于0，实际：{count}")

    if count > 10000:
        raise CountValueError(f"count不能超过10000，实际：{count}")

    return count


def validate_get_stock_daily_params(
    symbol: Any,
    start_date: Any = None,
    end_date: Any = None,
    count: Any = None,
    adjust: Any = "qfq",
) -> Dict[str, Any]:
    """验证 get_stock_daily 接口参数

    完整参数验证流程，参考 akshare 模式：

    Examples:
        >>> result = validate_get_stock_daily_params(
        ...     symbol="000001.XSHE",
        ...     start_date="2024-01-01",
        ...     end_date="2024-12-31",
        ...     adjust="qfq"
        ... )
        >>> result["symbol"]
        '000001'
    """
    validated_symbol = validate_symbol(symbol)

    validated_start_date = validate_date(start_date, "start_date")
    validated_end_date = validate_date(end_date, "end_date")

    validate_date_range(validated_start_date, validated_end_date)

    validated_count = validate_count(count)

    if validated_count is not None and (validated_start_date is not None or validated_end_date is not None):
        raise StockDailyValidationError(
            "count 参数与 start_date/end_date 互斥，不能同时指定"
        )

    validated_adjust = validate_adjust(adjust)

    return {
        "symbol": validated_symbol,
        "start_date": validated_start_date,
        "end_date": validated_end_date,
        "count": validated_count,
        "adjust": validated_adjust,
    }


def validate_get_stock_daily_result(result: Any) -> pd.DataFrame:
    """验证 get_stock_daily 接口返回结果

    Args:
        result: 接口返回结果

    Returns:
        验证通过的 DataFrame

    Raises:
        ReturnTypeError: 返回类型非法
        RequiredColumnsError: 必需列缺失
        EmptyDataError: 数据为空或全部为NaN
    """
    df = validate_return_type(result)

    if df.empty:
        raise EmptyDataError("返回数据为空")

    validate_required_columns(df, REQUIRED_COLUMNS)

    validate_index_is_datetime(df)

    numeric_columns = ["open", "high", "low", "close", "volume", "amount"]
    validate_not_all_nan(df, numeric_columns)

    return df


def validate_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """验证参数（兼容性别名）

    Args:
        params: 参数字典

    Returns:
        验证通过的参数字典
    """
    return validate_get_stock_daily_params(
        symbol=params.get("symbol"),
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
        count=params.get("count"),
        adjust=params.get("adjust", "qfq"),
    )


def validate_result(result: Any) -> pd.DataFrame:
    """验证结果（兼容性别名）

    Args:
        result: 接口返回结果

    Returns:
        验证通过的 DataFrame
    """
    return validate_get_stock_daily_result(result)


def validate_params_and_result(
    params: Dict[str, Any],
    result: Any,
) -> None:
    """验证参数和结果

    Args:
        params: 参数字典
        result: 接口返回结果

    Raises:
        StockDailyValidationError: 验证失败
    """
    validate_params(params)
    validate_result(result)


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=True)
