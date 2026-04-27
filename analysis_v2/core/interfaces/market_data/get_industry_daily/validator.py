"""get_industry_daily 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 行业名称非空验证
- 日期格式验证 (YYYY-MM-DD)
- 日期范围验证
- 返回类型检查 (pd.DataFrame)
- 必需列检查
- DatetimeIndex 验证
- NaN/空数据处理
"""

import re
from typing import Optional, List, Dict, Any

import pandas as pd


class IndustryDailyValidationError(Exception):
    """get_industry_daily 接口验证错误"""
    pass


class IndustryNameFormatError(IndustryDailyValidationError):
    """行业名称格式错误"""
    pass


class DateFormatError(IndustryDailyValidationError):
    """日期格式错误"""
    pass


class DateRangeError(IndustryDailyValidationError):
    """日期范围错误"""
    pass


class ReturnTypeError(IndustryDailyValidationError):
    """返回类型错误"""
    pass


class RequiredColumnsError(IndustryDailyValidationError):
    """必需列缺失错误"""
    pass


class EmptyDataError(IndustryDailyValidationError):
    """返回数据为空错误"""
    pass


DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

REQUIRED_COLUMNS = {"open", "high", "low", "close", "change_pct"}


def validate_industry_name(industry_name: Any) -> str:
    """验证并标准化行业名称

    Args:
        industry_name: 行业名称

    Returns:
        验证通过的行业名称

    Raises:
        IndustryNameFormatError: 行业名称格式非法

    Examples:
        >>> validate_industry_name("银行")
        '银行'
        >>> validate_industry_name("  半导体  ")
        '半导体'
    """
    if not isinstance(industry_name, str):
        raise IndustryNameFormatError(
            f"industry_name必须为字符串类型，实际：{type(industry_name).__name__}"
        )

    industry_name = industry_name.strip()

    if not industry_name:
        raise IndustryNameFormatError("industry_name不能为空")

    return industry_name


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
        raise DateFormatError(
            f"{param_name}必须为字符串类型，实际：{type(date_str).__name__}"
        )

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
        >>> df = pd.DataFrame({"open": [1.0], "close": [2.0]})
        >>> validate_return_type(df)
        open  close
        0   1.0   2.0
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
        >>> df = pd.DataFrame({
        ...     "open": [1.0],
        ...     "high": [2.0],
        ...     "low": [1.5],
        ...     "close": [2.0],
        ...     "change_pct": [0.05]
        ... })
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
        >>> df = pd.DataFrame({"open": [1.0, float('nan')], "close": [2.0, float('nan')]})
        >>> validate_not_all_nan(df, ["open", "close"])
        Traceback (most recent call last):
            ...
        EmptyDataError: 列 open, close 全部为NaN或空值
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


def validate_get_industry_daily_params(
    industry_name: Any,
    start_date: Any = None,
    end_date: Any = None,
) -> Dict[str, Any]:
    """验证 get_industry_daily 接口参数

    Examples:
        >>> result = validate_get_industry_daily_params(
        ...     industry_name="银行",
        ...     start_date="2024-01-01",
        ...     end_date="2024-12-31",
        ... )
        >>> result["industry_name"]
        '银行'
    """
    validated_industry_name = validate_industry_name(industry_name)

    validated_start_date = validate_date(start_date, "start_date")
    validated_end_date = validate_date(end_date, "end_date")

    validate_date_range(validated_start_date, validated_end_date)

    return {
        "industry_name": validated_industry_name,
        "start_date": validated_start_date,
        "end_date": validated_end_date,
    }


def validate_get_industry_daily_result(result: Any) -> pd.DataFrame:
    """验证 get_industry_daily 接口返回结果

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

    numeric_columns = ["open", "high", "low", "close", "volume", "amount", "change_pct"]
    validate_not_all_nan(df, numeric_columns)

    return df


def validate_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """验证参数（兼容性别名）

    Args:
        params: 参数字典

    Returns:
        验证通过的参数字典
    """
    return validate_get_industry_daily_params(
        industry_name=params.get("industry_name"),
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
    return validate_get_industry_daily_result(result)


def validate_params_and_result(
    params: Dict[str, Any],
    result: Any,
) -> None:
    """验证参数和结果

    Args:
        params: 参数字典
        result: 接口返回结果

    Raises:
        IndustryDailyValidationError: 验证失败
    """
    validate_params(params)
    validate_result(result)


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=True)
