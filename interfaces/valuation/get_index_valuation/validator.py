"""get_index_valuation 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 指数代码格式验证
- 返回类型检查 (pd.DataFrame)
- 必需列检查
- NaN/空数据处理

必需列：pe, pb
"""

import re
from typing import Optional, Dict, Any

import pandas as pd

from ..._shared import (
    validate_index_code,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_index_is_datetime,
    IndexCodeFormatError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
)


class GetIndexValuationValidationError(Exception):
    """get_index_valuation 接口验证错误"""
    pass


REQUIRED_COLUMNS = {"pe", "pb"}


def validate_get_index_valuation_params(
    index_symbol: Any,
) -> Dict[str, Any]:
    """验证 get_index_valuation 接口参数

    Args:
        index_symbol: 指数代码

    Returns:
        验证通过的参数字典

    Examples:
        >>> result = validate_get_index_valuation_params(
        ...     index_symbol="000001"
        ... )
        >>> result["index_symbol"]
        '000001'
    """
    validated_index_symbol = validate_index_code(index_symbol)

    return {
        "index_symbol": validated_index_symbol,
    }


def validate_get_index_valuation_result(result: Any) -> pd.DataFrame:
    """验证 get_index_valuation 接口返回结果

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

    validate_not_all_nan(df, list(REQUIRED_COLUMNS))

    return df


def validate_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """验证参数（兼容性别名）

    Args:
        params: 参数字典

    Returns:
        验证通过的参数字典
    """
    return validate_get_index_valuation_params(
        index_symbol=params.get("index_symbol"),
    )


def validate_result(result: Any) -> pd.DataFrame:
    """验证结果（兼容性别名）

    Args:
        result: 接口返回结果

    Returns:
        验证通过的 DataFrame
    """
    return validate_get_index_valuation_result(result)


def validate_params_and_result(
    params: Dict[str, Any],
    result: Any,
) -> None:
    """验证参数和结果

    Args:
        params: 参数字典
        result: 接口返回结果

    Raises:
        GetIndexValuationValidationError: 验证失败
    """
    validate_params(params)
    validate_result(result)


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=True)