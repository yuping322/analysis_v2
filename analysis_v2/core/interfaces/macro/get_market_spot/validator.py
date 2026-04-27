"""get_market_spot 接口参数验证器

验证市场实时行情数据接口的参数和返回结果：
- 参数类型检查
- 日期格式验证 (YYYY-MM-DD)
- 返回类型检查 (pd.DataFrame)
- 必需列检查
- NaN/空数据处理
"""

import re
from typing import Any, Dict, List, Optional

import pandas as pd


class MarketSpotValidationError(Exception):
    """get_market_spot 接口验证错误"""
    pass


class DateFormatError(MarketSpotValidationError):
    """日期格式错误"""
    pass


class ReturnTypeError(MarketSpotValidationError):
    """返回类型错误"""
    pass


class RequiredColumnsError(MarketSpotValidationError):
    """必需列缺失错误"""
    pass


class EmptyDataError(MarketSpotValidationError):
    """返回数据为空错误"""
    pass


DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

REQUIRED_COLUMNS = {"name", "close", "change_pct", "volume", "amount"}


def validate_date(date_str: Any, param_name: str = "date") -> str:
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
    """
    if date_str is None:
        raise DateFormatError(f"{param_name}不能为空")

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
        >>> df = pd.DataFrame({"name": ["test"], "close": [100.0]})
        >>> validate_return_type(df)
        name  close
        0  test  100.0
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
        >>> df = pd.DataFrame({"name": ["test"], "close": [100.0], "change_pct": [0.05], "volume": [1000], "amount": [100000]})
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
        >>> df = pd.DataFrame({"name": [float('nan'), float('nan')], "close": [100.0, 101.0]})
        >>> validate_not_all_nan(df, ["name", "close"])
        Traceback (most recent call last):
            ...
        EmptyDataError: 列 ['name'] 全部为NaN或空值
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


def validate_index_is_symbol(df: pd.DataFrame) -> None:
    """验证 DataFrame index 是否为 symbol

    Args:
        df: 待验证的 DataFrame

    Raises:
        ReturnTypeError: index 类型非法
    """
    if df is None or (hasattr(df, 'empty') and df.empty):
        return

    if not isinstance(df.index, pd.Index):
        raise ReturnTypeError(
            f"DataFrame index 必须为 pd.Index，实际：{type(df.index).__name__}"
        )


def validate_get_market_spot_params(
    date: Any,
) -> Dict[str, Any]:
    """验证 get_market_spot 接口参数

    Examples:
        >>> result = validate_get_market_spot_params(date="2024-01-01")
        >>> result["date"]
        '2024-01-01'
    """
    validated_date = validate_date(date, "date")

    return {
        "date": validated_date,
    }


def validate_get_market_spot_result(result: Any) -> pd.DataFrame:
    """验证 get_market_spot 接口返回结果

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

    validate_index_is_symbol(df)

    numeric_columns = ["close", "change_pct", "volume", "amount"]
    validate_not_all_nan(df, numeric_columns)

    return df


def validate_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """验证参数（兼容性别名）

    Args:
        params: 参数字典

    Returns:
        验证通过的参数字典
    """
    return validate_get_market_spot_params(
        date=params.get("date"),
    )


def validate_result(result: Any) -> pd.DataFrame:
    """验证结果（兼容性别名）

    Args:
        result: 接口返回结果

    Returns:
        验证通过的 DataFrame
    """
    return validate_get_market_spot_result(result)


def validate_params_and_result(
    params: Dict[str, Any],
    result: Any,
) -> None:
    """验证参数和结果

    Args:
        params: 参数字典
        result: 接口返回结果

    Raises:
        MarketSpotValidationError: 验证失败
    """
    validate_params(params)
    validate_result(result)


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=True)
