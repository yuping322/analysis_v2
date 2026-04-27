"""数据质量检查模块

提供可组合的数据质量检查函数，用于验证 DataFrame 的数据质量。

Functions:
    check_not_empty: 检查 DataFrame 是否为空
    check_columns: 检查必需列是否存在
    check_numeric_columns: 检查列是否为数值类型
    check_datetime_index: 检查索引是否为 DatetimeIndex
    check_not_all_nan: 检查列是否不全是 NaN
"""

from typing import List

import pandas as pd

from ._shared import EmptyDataError, RequiredColumnsError, ReturnTypeError


def check_not_empty(df: pd.DataFrame) -> None:
    """检查 DataFrame 是否为空

    Args:
        df: 待检查的 DataFrame

    Raises:
        EmptyDataError: 当 DataFrame 为空时抛出
    """
    if df.empty:
        raise EmptyDataError("DataFrame 为空")


def check_columns(df: pd.DataFrame, required_columns: set) -> None:
    """检查 DataFrame 是否包含必需列

    Args:
        df: 待检查的 DataFrame
        required_columns: 必需的列名集合

    Raises:
        RequiredColumnsError: 当缺少必需列时抛出
    """
    missing = required_columns - set(df.columns)
    if missing:
        raise RequiredColumnsError(f"缺少必需列: {sorted(missing)}")


def check_numeric_columns(df: pd.DataFrame, columns: List[str]) -> None:
    """检查指定列是否为数值类型

    Args:
        df: 待检查的 DataFrame
        columns: 需要检查的列名列表

    Raises:
        StockMinuteValidationError: 当列包含非数值数据时抛出
    """
    from .market_data.get_stock_minute.validator import StockMinuteValidationError

    for col in columns:
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                non_numeric = df[~df[col].apply(lambda x: isinstance(x, (int, float)) or pd.isna(x))]
                if not non_numeric.empty:
                    raise StockMinuteValidationError(
                        f"列 '{col}' 包含非数值数据: {non_numeric[col].head().tolist()}"
                    )


def check_datetime_index(df: pd.DataFrame) -> None:
    """检查 DataFrame 索引是否为 DatetimeIndex

    Args:
        df: 待检查的 DataFrame

    Raises:
        ReturnTypeError: 当索引不是 DatetimeIndex 时抛出
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ReturnTypeError(f"索引应为 DatetimeIndex，实际为 {type(df.index).__name__}")


def check_not_all_nan(df: pd.DataFrame, columns: List[str]) -> None:
    """检查指定列是否不全是 NaN

    Args:
        df: 待检查的 DataFrame
        columns: 需要检查的列名列表

    Raises:
        EmptyDataError: 当所有指定列全为 NaN 时抛出
    """
    all_nan = all(
        df[col].isna().all() if col in df.columns else True
        for col in columns
    )
    if all_nan:
        raise EmptyDataError(f"列 {columns} 全部为 NaN 值")
