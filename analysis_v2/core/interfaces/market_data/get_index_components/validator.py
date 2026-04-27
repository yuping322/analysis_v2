"""get_index_components 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 日期格式验证 (YYYY-MM-DD)
- 指数代码格式验证 (6位数字)
- 返回类型检查 (List[str])
"""

import re
from typing import Optional, List, Dict, Any

import pandas as pd


class IndexComponentsValidationError(Exception):
    """get_index_components 接口验证错误"""
    pass


class IndexCodeFormatError(IndexComponentsValidationError):
    """指数代码格式错误"""
    pass


class DateFormatError(IndexComponentsValidationError):
    """日期格式错误"""
    pass


class ReturnTypeError(IndexComponentsValidationError):
    """返回类型错误"""
    pass


DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

INDEX_CODE_PATTERN = re.compile(r"^\d{6}$")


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
        >>> validate_index_symbol("000001.SH")
        '000001'
    """
    if not isinstance(index_symbol, str):
        raise IndexCodeFormatError(f"指数代码必须为字符串类型，实际：{type(index_symbol).__name__}")

    index_symbol = index_symbol.strip()

    if not index_symbol:
        raise IndexCodeFormatError("指数代码不能为空")

    if "." in index_symbol:
        code, suffix = index_symbol.split(".", 1)
        suffix = suffix.upper()
        if suffix not in ("XSHG", "XSHE", "SH", "SZ"):
            raise IndexCodeFormatError(f"不支持的交易所后缀：{suffix}，可选：XSHG/XSHE/SH/SZ")
        if not code.isdigit() or len(code) != 6:
            raise IndexCodeFormatError(f"指数代码必须为6位数字，实际：{code}")
        return code

    if not index_symbol.isdigit():
        raise IndexCodeFormatError(f"指数代码必须为6位数字，实际：{index_symbol}")

    if len(index_symbol) != 6:
        raise IndexCodeFormatError(f"指数代码必须为6位数字，实际长度：{len(index_symbol)}")

    return index_symbol


def validate_date(date_str: Any, param_name: str) -> str:
    """验证日期格式

    Args:
        date_str: 日期字符串
        param_name: 参数名称（用于错误信息）

    Returns:
        验证通过的日期字符串

    Raises:
        DateFormatError: 日期格式非法

    Examples:
        >>> validate_date("2024-01-01", "date")
        '2024-01-01'
        >>> validate_date(None, "date")
        Traceback (most recent call last):
            ...
        DateFormatError: date必须为字符串类型，实际：NoneType
    """
    if date_str is None:
        raise DateFormatError(f"{param_name}必须为字符串类型，实际：{type(date_str).__name__}")

    if not isinstance(date_str, str):
        raise DateFormatError(f"{param_name}必须为字符串类型，实际：{type(date_str).__name__}")

    date_str = date_str.strip()

    if not date_str:
        raise DateFormatError(f"{param_name}不能为空")

    if not DATE_PATTERN.match(date_str):
        raise DateFormatError(
            f"{param_name}格式非法，应为YYYY-MM-DD，实际：{date_str}"
        )

    try:
        pd.Timestamp(date_str)
    except Exception:
        raise DateFormatError(f"{param_name}日期值非法：{date_str}")

    return date_str


def validate_return_type(result: Any) -> List[str]:
    """验证返回类型

    Args:
        result: 函数返回结果

    Returns:
        验证通过的股票代码列表

    Raises:
        ReturnTypeError: 返回类型非法

    Examples:
        >>> validate_return_type(["000001", "600000"])
        ['000001', '600000']
    """
    if not isinstance(result, list):
        raise ReturnTypeError(
            f"返回类型必须为list，实际：{type(result).__name__}"
        )

    for item in result:
        if not isinstance(item, str):
            raise ReturnTypeError(
                f"股票代码必须为字符串类型，实际：{type(item).__name__}"
            )

    return result


def validate_get_index_components_params(
    index_symbol: Any,
    date: Any,
) -> Dict[str, Any]:
    """验证 get_index_components 接口参数

    完整参数验证流程，参考 akshare 模式：

    Examples:
        >>> result = validate_get_index_components_params(
        ...     index_symbol="000001",
        ...     date="2024-01-01",
        ... )
        >>> result["index_symbol"]
        '000001'
    """
    validated_index_symbol = validate_index_symbol(index_symbol)
    validated_date = validate_date(date, "date")

    return {
        "index_symbol": validated_index_symbol,
        "date": validated_date,
    }


def validate_get_index_components_result(result: Any) -> List[str]:
    """验证 get_index_components 接口返回结果

    Args:
        result: 接口返回结果

    Returns:
        验证通过的股票代码列表

    Raises:
        ReturnTypeError: 返回类型非法
    """
    return validate_return_type(result)


def validate_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """验证参数（兼容性别名）

    Args:
        params: 参数字典

    Returns:
        验证通过的参数字典
    """
    return validate_get_index_components_params(
        index_symbol=params.get("index_symbol"),
        date=params.get("date"),
    )


def validate_result(result: Any) -> List[str]:
    """验证结果（兼容性别名）

    Args:
        result: 接口返回结果

    Returns:
        验证通过的股票代码列表
    """
    return validate_get_index_components_result(result)


def validate_params_and_result(
    params: Dict[str, Any],
    result: Any,
) -> None:
    """验证参数和结果

    Args:
        params: 参数字典
        result: 接口返回结果

    Raises:
        IndexComponentsValidationError: 验证失败
    """
    validate_params(params)
    validate_result(result)


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=True)