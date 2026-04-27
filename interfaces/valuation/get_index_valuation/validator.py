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
from typing import Optional, List, Dict, Any

import pandas as pd


class GetIndexValuationValidationError(Exception):
    """get_index_valuation 接口验证错误"""
    pass


class IndexCodeFormatError(GetIndexValuationValidationError):
    """指数代码格式错误"""
    pass


class ReturnTypeError(GetIndexValuationValidationError):
    """返回类型错误"""
    pass


class RequiredColumnsError(GetIndexValuationValidationError):
    """必需列缺失错误"""
    pass


class EmptyDataError(GetIndexValuationValidationError):
    """返回数据为空错误"""
    pass


INDEX_CODE_PATTERN = re.compile(r"^\d{6}$")

REQUIRED_COLUMNS = {"pe", "pb"}


def validate_index_symbol(index_symbol: Any) -> str:
    """验证并标准化指数代码

    Args:
        index_symbol: 指数代码

    Returns:
        标准化的指数代码 (6位数字)

    Raises:
        IndexCodeFormatError: 指数代码格式非法

    Examples:
        >>> validate_index_symbol("000001")
        '000001'
        >>> validate_index_symbol("399001")
        '399001'
    """
    if not isinstance(index_symbol, str):
        raise IndexCodeFormatError(f"指数代码必须为字符串类型，实际：{type(index_symbol).__name__}")

    index_symbol = index_symbol.strip()

    if not index_symbol:
        raise IndexCodeFormatError("指数代码不能为空")

    if not index_symbol.isdigit():
        raise IndexCodeFormatError(f"指数代码必须为6位数字，实际：{index_symbol}")

    if len(index_symbol) != 6:
        raise IndexCodeFormatError(f"指数代码必须为6位数字，实际长度：{len(index_symbol)}")

    return index_symbol


def validate_return_type(result: Any) -> pd.DataFrame:
    """验证返回类型

    Args:
        result: 函数返回结果

    Returns:
        验证通过的 DataFrame

    Raises:
        ReturnTypeError: 返回类型非法

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({"pe": [1.0], "pb": [2.0]})
        >>> validate_return_type(df)
        pe  pb
        0  1.0  2.0
    """
    if not isinstance(result, pd.DataFrame):
        raise ReturnTypeError(
            f"返回类型必须为pd.DataFrame，实际：{type(result).__name__}"
        )

    return result


def validate_required_columns(df: pd.DataFrame) -> None:
    """验证必需列是否存在

    Args:
        df: 待验证的 DataFrame

    Raises:
        RequiredColumnsError: 必需列缺失

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({"pe": [10.5], "pb": [1.2]})
        >>> validate_required_columns(df)
    """
    if df is None or (hasattr(df, 'empty') and df.empty):
        return

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise RequiredColumnsError(
            f"返回数据缺少必需列：{missing_columns}，当前列：{list(df.columns)}"
        )


def validate_not_all_nan(df: pd.DataFrame, columns: List[str]) -> None:
    """验证指定列不全部为 NaN

    Args:
        df: 待验证的 DataFrame
        columns: 需要检查的列名列表

    Raises:
        EmptyDataError: 所有值均为 NaN

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({"pe": [10.5, float('nan')], "pb": [1.2, float('nan')]})
        >>> validate_not_all_nan(df, ["pe", "pb"])
    """
    if df is None or (hasattr(df, 'empty') and df.empty):
        raise EmptyDataError("返回数据为空")

    all_nan_cols = []
    for col in columns:
        if col in df.columns:
            if df[col].isna().all():
                all_nan_cols.append(col)

    if all_nan_cols:
        raise EmptyDataError(
            f"列 {all_nan_cols} 全部为NaN或空值"
        )


def validate_index_is_datetime(df: pd.DataFrame) -> None:
    """验证 DataFrame index 是否为 DatetimeIndex

    Args:
        df: 待验证的 DataFrame

    Raises:
        ReturnTypeError: index 类型非法
    """
    if df is None or (hasattr(df, 'empty') and df.empty):
        return

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ReturnTypeError(
            f"DataFrame index 必须为 pd.DatetimeIndex，实际：{type(df.index).__name__}"
        )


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
    validated_index_symbol = validate_index_symbol(index_symbol)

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

    validate_required_columns(df)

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