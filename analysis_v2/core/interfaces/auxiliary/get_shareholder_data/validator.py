"""get_shareholder_data 接口验证器

基于 akshare 模式的股东数据验证实现，包括：
- 参数类型检查
- 日期格式验证 (YYYY-MM-DD)
- 股票代码格式验证 (6位数字)
- 日期范围验证
- 返回类型检查 (pd.DataFrame)
- 必需列检查 (num_shareholders, num_shareholders_change, avg_hold_shares)
- NaN/空数据处理
"""

from typing import Any, Dict, List, Optional

import pandas as pd

from ..._shared import (
    validate_symbol, validate_date, validate_date_range,
    validate_return_type, validate_required_columns, validate_not_all_nan,
    validate_index_is_datetime,
    StockCodeFormatError, DateFormatError,
    DateRangeError, ReturnTypeError, RequiredColumnsError, EmptyDataError,
)


class ShareholderDataValidationError(Exception):
    """get_shareholder_data 接口验证错误"""
    pass


REQUIRED_COLUMNS = {"num_shareholders", "num_shareholders_change", "avg_hold_shares"}

REQUIRED_NUMERIC_COLUMNS = ["num_shareholders", "num_shareholders_change", "avg_hold_shares"]


def validate_shareholder_data_params(
    symbol: Any,
    start_date: Any = None,
    end_date: Any = None,
) -> Dict[str, Any]:
    """验证 get_shareholder_data 接口参数

    Args:
        symbol: 股票代码
        start_date: 开始日期 (YYYY-MM-DD)
        end_date: 结束日期 (YYYY-MM-DD)

    Returns:
        验证通过的参数字典

    Raises:
        ShareholderDataValidationError: 参数验证失败

    Examples:
        >>> result = validate_shareholder_data_params(
        ...     symbol="000001.XSHE",
        ...     start_date="2024-01-01",
        ...     end_date="2024-12-31",
        ... )
        >>> result["symbol"]
        '000001'
    """
    validated_symbol = validate_symbol(symbol)

    validated_start_date = validate_date(start_date, "start_date")
    validated_end_date = validate_date(end_date, "end_date")

    validate_date_range(validated_start_date, validated_end_date)

    return {
        "symbol": validated_symbol,
        "start_date": validated_start_date,
        "end_date": validated_end_date,
    }


def validate_shareholder_data_result(result: Any) -> pd.DataFrame:
    """验证 get_shareholder_data 接口返回结果

    Args:
        result: 接口返回结果

    Returns:
        验证通过的 DataFrame

    Raises:
        ReturnTypeError: 返回类型非法
        RequiredColumnsError: 必需列缺失
        EmptyDataError: 数据为空或全部为NaN
        ShareholderDataValidationError: index 不是 DatetimeIndex
    """
    df = validate_return_type(result)

    if df.empty:
        raise EmptyDataError("返回数据为空")

    validate_required_columns(df, REQUIRED_COLUMNS)

    validate_index_is_datetime(df)

    validate_not_all_nan(df, REQUIRED_NUMERIC_COLUMNS)

    return df


def validate_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """验证参数（兼容性别名）

    Args:
        params: 参数字典

    Returns:
        验证通过的参数字典
    """
    return validate_shareholder_data_params(
        symbol=params.get("symbol"),
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
    )


def validate_result(result: Any) -> pd.DataFrame:
    """验证结果（兼容性别名）

    Args:
        result: 接口返回结果

    Returns:
        验证通过的 DataFrame
    """
    return validate_shareholder_data_result(result)


def validate_params_and_result(
    params: Dict[str, Any],
    result: Any,
) -> None:
    """验证参数和结果

    Args:
        params: 参数字典
        result: 接口返回结果

    Raises:
        ShareholderDataValidationError: 验证失败
    """
    validate_params(params)
    validate_result(result)


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=True)