"""get_industry_list 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 枚举值验证 (level)
- 返回类型检查 (List[str])
- 空列表检查
"""

from typing import List, Dict, Any

import pandas as pd


class IndustryListValidationError(Exception):
    """get_industry_list 接口验证错误"""
    pass


class LevelError(IndustryListValidationError):
    """level 参数错误"""
    pass


class ReturnTypeError(IndustryListValidationError):
    """返回类型错误"""
    pass


class EmptyDataError(IndustryListValidationError):
    """返回数据为空错误"""
    pass


VALID_LEVELS = ("sw_l1", "sw_l2", "sw_l3")


def validate_level(level: Any) -> str:
    """验证 level 参数

    Args:
        level: 行业级别

    Returns:
        验证通过的 level 值

    Raises:
        LevelError: level 参数非法

    Examples:
        >>> validate_level("sw_l1")
        'sw_l1'
        >>> validate_level("sw_l2")
        'sw_l2'
        >>> validate_level("sw_l3")
        'sw_l3'
        >>> validate_level(None)
        'sw_l1'
        >>> validate_level("")
        'sw_l1'
    """
    if level is None:
        return "sw_l1"

    if not isinstance(level, str):
        raise LevelError(
            f"level参数必须为字符串类型，实际：{type(level).__name__}"
        )

    level = level.strip()

    if level == "":
        return "sw_l1"

    if level not in VALID_LEVELS:
        raise LevelError(
            f"level参数非法：{level}，可选：sw_l1/sw_l2/sw_l3"
        )

    return level


def validate_return_type(result: Any) -> List[str]:
    """验证返回类型

    Args:
        result: 函数返回结果

    Returns:
        验证通过的列表

    Raises:
        ReturnTypeError: 返回类型非法

    Examples:
        >>> validate_return_type(["银行", "半导体"])
        ['银行', '半导体']
    """
    if not isinstance(result, list):
        raise ReturnTypeError(
            f"返回类型必须为List[str]，实际：{type(result).__name__}"
        )

    for item in result:
        if not isinstance(item, str):
            raise ReturnTypeError(
                f"返回列表元素必须为字符串类型，实际：{type(item).__name__}"
            )

    return result


def validate_not_empty(result: List[str]) -> List[str]:
    """验证列表不为空

    Args:
        result: 验证后的列表

    Returns:
        验证通过的列表

    Raises:
        EmptyDataError: 列表为空

    Examples:
        >>> validate_not_empty(["银行", "半导体"])
        ['银行', '半导体']
    """
    if not result:
        raise EmptyDataError("返回数据为空")

    return result


def validate_get_industry_list_params(
    level: Any = "sw_l1",
) -> Dict[str, Any]:
    """验证 get_industry_list 接口参数

    Examples:
        >>> result = validate_get_industry_list_params()
        >>> result["level"]
        'sw_l1'
        >>> result = validate_get_industry_list_params(level="sw_l2")
        >>> result["level"]
        'sw_l2'
    """
    validated_level = validate_level(level)

    return {
        "level": validated_level,
    }


def validate_get_industry_list_result(result: Any) -> List[str]:
    """验证 get_industry_list 接口返回结果

    Args:
        result: 接口返回结果

    Returns:
        验证通过的列表

    Raises:
        ReturnTypeError: 返回类型非法
        EmptyDataError: 数据为空
    """
    validated_result = validate_return_type(result)

    validate_not_empty(validated_result)

    return validated_result


def validate_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """验证参数（兼容性别名）

    Args:
        params: 参数字典

    Returns:
        验证通过的参数字典
    """
    return validate_get_industry_list_params(
        level=params.get("level", "sw_l1"),
    )


def validate_result(result: Any) -> List[str]:
    """验证结果（兼容性别名）

    Args:
        result: 接口返回结果

    Returns:
        验证通过的列表
    """
    return validate_get_industry_list_result(result)


def validate_params_and_result(
    params: Dict[str, Any],
    result: Any,
) -> None:
    """验证参数和结果

    Args:
        params: 参数字典
        result: 接口返回结果

    Raises:
        IndustryListValidationError: 验证失败
    """
    validate_params(params)
    validate_result(result)


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=True)
