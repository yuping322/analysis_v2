"""get_trading_calendar 接口参数验证器

验证：
- 参数类型检查 (start_date, end_date)
- 日期格式验证 (YYYY-MM-DD)
- 日期范围验证
- 返回类型检查 (pd.DatetimeIndex)
"""

import re
from typing import Any, Optional

import pandas as pd


class TradingCalendarValidationError(Exception):
    """get_trading_calendar 接口验证错误"""
    pass


class DateFormatError(TradingCalendarValidationError):
    """日期格式错误"""
    pass


class DateRangeError(TradingCalendarValidationError):
    """日期范围错误"""
    pass


class ReturnTypeError(TradingCalendarValidationError):
    """返回类型错误"""
    pass


DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def validate_date(date_str: Any, param_name: str) -> Optional[str]:
    """验证日期格式

    Args:
        date_str: 日期字符串
        param_name: 参数名称（用于错误信息）

    Returns:
        验证通过的日期字符串

    Raises:
        DateFormatError: 日期格式非法

    Examples:
        >>> validate_date("2024-01-01", "start_date")
        '2024-01-01'
        >>> validate_date(None, "start_date") is None
        True
    """
    if date_str is None:
        return None

    if not isinstance(date_str, str):
        raise DateFormatError(f"{param_name}必须为字符串类型，实际：{type(date_str).__name__}")

    date_str = date_str.strip()

    if not date_str:
        return None

    if not DATE_PATTERN.match(date_str):
        raise DateFormatError(
            f"{param_name}格式非法，应为YYYY-MM-DD，实际：{date_str}"
        )

    try:
        pd.Timestamp(date_str)
    except Exception:
        raise DateFormatError(f"{param_name}日期值非法：{date_str}")

    return date_str


def validate_date_range(
    start_date: Optional[str],
    end_date: Optional[str],
) -> None:
    """验证日期范围

    Args:
        start_date: 开始日期
        end_date: 结束日期

    Raises:
        DateRangeError: 日期范围非法

    Examples:
        >>> validate_date_range("2024-01-01", "2024-12-31")
        >>> validate_date_range("2024-12-31", "2024-01-01")
        Traceback (most recent call last):
            ...
        DateRangeError: start_date 2024-12-31 不能大于 end_date 2024-01-01
    """
    if start_date and end_date:
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)
        if start_ts > end_ts:
            raise DateRangeError(
                f"start_date {start_date} 不能大于 end_date {end_date}"
            )


def validate_return_type(result: Any) -> pd.DatetimeIndex:
    """验证返回类型

    Args:
        result: 函数返回结果

    Returns:
        验证通过的 DatetimeIndex

    Raises:
        ReturnTypeError: 返回类型非法

    Examples:
        >>> idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        >>> validate_return_type(idx)
        DatetimeIndex(['2024-01-01', '2024-01-02'], dtype='datetime64[ns]', freq=None)
    """
    if not isinstance(result, pd.DatetimeIndex):
        raise ReturnTypeError(
            f"返回类型必须为pd.DatetimeIndex，实际：{type(result).__name__}"
        )

    return result


def validate_get_trading_calendar_params(
    start_date: Any = None,
    end_date: Any = None,
) -> dict:
    """验证 get_trading_calendar 接口参数

    Args:
        start_date: 开始日期 (YYYY-MM-DD)
        end_date: 结束日期 (YYYY-MM-DD)

    Returns:
        验证通过的参数字典

    Raises:
        TradingCalendarValidationError: 验证失败

    Examples:
        >>> result = validate_get_trading_calendar_params(
        ...     start_date="2024-01-01",
        ...     end_date="2024-12-31"
        ... )
        >>> result["start_date"]
        '2024-01-01'
    """
    validated_start_date = validate_date(start_date, "start_date")
    validated_end_date = validate_date(end_date, "end_date")

    validate_date_range(validated_start_date, validated_end_date)

    return {
        "start_date": validated_start_date,
        "end_date": validated_end_date,
    }


def validate_get_trading_calendar_result(result: Any) -> pd.DatetimeIndex:
    """验证 get_trading_calendar 接口返回结果

    Args:
        result: 接口返回结果

    Returns:
        验证通过的 DatetimeIndex

    Raises:
        ReturnTypeError: 返回类型非法

    Examples:
        >>> idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
        >>> validate_get_trading_calendar_result(idx)
        DatetimeIndex(['2024-01-01', '2024-01-02', '2024-01-03'], dtype='datetime64[ns]', freq=None)
    """
    return validate_return_type(result)


def validate_params(params: dict) -> dict:
    """验证参数（兼容性别名）

    Args:
        params: 参数字典

    Returns:
        验证通过的参数字典
    """
    return validate_get_trading_calendar_params(
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
    )


def validate_result(result: Any) -> pd.DatetimeIndex:
    """验证结果（兼容性别名）

    Args:
        result: 接口返回结果

    Returns:
        验证通过的 DatetimeIndex
    """
    return validate_get_trading_calendar_result(result)


def validate_params_and_result(
    params: dict,
    result: Any,
) -> None:
    """验证参数和结果

    Args:
        params: 参数字典
        result: 接口返回结果

    Raises:
        TradingCalendarValidationError: 验证失败
    """
    validate_params(params)
    validate_result(result)


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=True)