"""get_stock_daily_batch 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 日期格式验证 (YYYY-MM-DD)
- 枚举值验证 (adjust)
- 股票代码列表格式验证
- 数值范围验证 (count > 0, start_date <= end_date)
- 返回类型检查 (Dict[str, pd.DataFrame])
- 每个股票的必需列检查
- NaN/空数据处理
"""

import re
from typing import Optional, List, Dict, Any, Union

import pandas as pd

from ..get_stock_daily.validator import (
    validate_symbol as _validate_symbol,
    validate_date as _validate_date,
    validate_adjust as _validate_adjust,
    validate_count as _validate_count,
    validate_date_range as _validate_date_range,
    validate_return_type as _validate_return_type,
    validate_required_columns as _validate_required_columns,
    validate_not_all_nan as _validate_not_all_nan,
    validate_index_is_datetime as _validate_index_is_datetime,
    StockDailyValidationError,
    StockCodeFormatError,
    DateFormatError,
    AdjustTypeError,
    CountValueError,
    DateRangeError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    REQUIRED_COLUMNS as _REQUIRED_COLUMNS,
    DATE_PATTERN,
    VALID_ADJUST_TYPES,
)


class SymbolsTypeError(StockDailyValidationError):
    """symbols 参数类型错误"""
    pass


class SymbolsEmptyError(StockDailyValidationError):
    """symbols 列表为空错误"""
    pass


class SymbolsItemError(StockDailyValidationError):
    """symbols 列表中某项格式错误"""
    pass


class ReturnDictTypeError(StockDailyValidationError):
    """返回字典类型错误"""
    pass


class ReturnDictItemError(StockDailyValidationError):
    """返回字典中某项数据错误"""
    pass


REQUIRED_COLUMNS = _REQUIRED_COLUMNS


def validate_symbol(symbol: Any) -> str:
    """验证并标准化股票代码

    Args:
        symbol: 股票代码

    Returns:
        标准化的股票代码 (6位数字)

    Raises:
        StockCodeFormatError: 股票代码格式非法
    """
    return _validate_symbol(symbol)


def validate_date(date_str: Any, param_name: str) -> Optional[str]:
    """验证日期格式

    Args:
        date_str: 日期字符串
        param_name: 参数名称（用于错误信息）

    Returns:
        验证通过的日期字符串

    Raises:
        DateFormatError: 日期格式非法
    """
    return _validate_date(date_str, param_name)


def validate_adjust(adjust: Any) -> str:
    """验证复权类型参数

    Args:
        adjust: 复权类型

    Returns:
        验证通过的复权类型

    Raises:
        AdjustTypeError: 复权类型非法
    """
    return _validate_adjust(adjust)


def validate_count(count: Any) -> Optional[int]:
    """验证 count 参数

    Args:
        count: 数据条数

    Returns:
        验证通过的 count 值

    Raises:
        CountValueError: count 值非法
    """
    return _validate_count(count)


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
    """
    return _validate_date_range(start_date, end_date)


def validate_return_type(result: Any) -> pd.DataFrame:
    """验证返回类型

    Args:
        result: 函数返回结果

    Returns:
        验证通过的 DataFrame

    Raises:
        ReturnTypeError: 返回类型非法
    """
    return _validate_return_type(result)


def validate_required_columns(df: pd.DataFrame) -> None:
    """验证必需列是否存在

    Args:
        df: 待验证的 DataFrame

    Raises:
        RequiredColumnsError: 必需列缺失
    """
    return _validate_required_columns(df)


def validate_not_all_nan(df: pd.DataFrame, columns: List[str]) -> None:
    """验证指定列不全部为 NaN

    Args:
        df: 待验证的 DataFrame
        columns: 需要检查的列名列表

    Raises:
        EmptyDataError: 所有值均为 NaN
    """
    return _validate_not_all_nan(df, columns)


def validate_index_is_datetime(df: pd.DataFrame) -> None:
    """验证 DataFrame index 是否为 DatetimeIndex

    Args:
        df: 待验证的 DataFrame

    Raises:
        ReturnTypeError: index 类型非法
    """
    return _validate_index_is_datetime(df)


def validate_symbols(symbols: Any) -> List[str]:
    """验证股票代码列表

    Args:
        symbols: 股票代码列表

    Returns:
        验证通过的标准股票代码列表

    Raises:
        SymbolsTypeError: symbols 类型非法
        SymbolsEmptyError: symbols 列表为空
        SymbolsItemError: 列表中某项格式非法

    Examples:
        >>> validate_symbols(["000001.XSHE", "600000.SH"])
        ['000001', '600000']
        >>> validate_symbols(["000001", "600000"])
        ['000001', '600000']
    """
    if symbols is None:
        raise SymbolsTypeError("symbols 不能为 None")

    if not isinstance(symbols, (list, tuple)):
        raise SymbolsTypeError(
            f"symbols 必须为 list 或 tuple 类型，实际：{type(symbols).__name__}"
        )

    if len(symbols) == 0:
        raise SymbolsEmptyError("symbols 列表不能为空")

    if len(symbols) > 100:
        raise SymbolsTypeError(
            f"symbols 列表长度不能超过100，实际：{len(symbols)}"
        )

    validated_symbols = []
    seen = set()
    for i, symbol in enumerate(symbols):
        try:
            validated = validate_symbol(symbol)
            if validated in seen:
                raise SymbolsItemError(
                    f"symbols 列表中存在重复股票代码：{symbol}"
                )
            validated_symbols.append(validated)
            seen.add(validated)
        except StockCodeFormatError as e:
            raise SymbolsItemError(
                f"symbols[{i}] 格式错误：{symbol}，错误：{str(e)}"
            )

    return validated_symbols


def validate_return_dict(result: Any) -> Dict[str, pd.DataFrame]:
    """验证返回字典类型

    Args:
        result: 函数返回结果

    Returns:
        验证通过的字典

    Raises:
        ReturnDictTypeError: 返回类型非法

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({"open": [1.0]})
        >>> result = validate_return_dict({"000001": df})
        >>> type(result)
        <class 'dict'>
    """
    if not isinstance(result, dict):
        raise ReturnDictTypeError(
            f"返回类型必须为 dict，实际：{type(result).__name__}"
        )

    return result


def validate_return_dict_item(symbol: str, df: Any) -> pd.DataFrame:
    """验证返回字典中单个 DataFrame

    Args:
        symbol: 股票代码
        df: DataFrame

    Returns:
        验证通过的 DataFrame

    Raises:
        ReturnDictItemError: DataFrame 验证失败

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({"open": [1.0], "high": [2.0], "low": [0.5], "close": [1.5]})
        >>> validate_return_dict_item("000001", df)
        open  high  low  close
        0   1.0   2.0  0.5   1.5
    """
    try:
        validated_df = validate_return_type(df)
        return validated_df
    except ReturnTypeError as e:
        raise ReturnDictItemError(
            f"股票 {symbol} 的返回数据验证失败：{str(e)}"
        )


def validate_return_dict_all_items(result: Dict[str, pd.DataFrame]) -> None:
    """验证返回字典中所有 DataFrame

    Args:
        result: 股票代码到 DataFrame 的字典

    Raises:
        ReturnDictItemError: 某个 DataFrame 验证失败
        EmptyDataError: 所有股票数据都为空
    """
    if not result:
        raise EmptyDataError("所有股票返回数据均为空")

    non_empty_count = 0
    for symbol, df in result.items():
        if df is None or (hasattr(df, 'empty') and df.empty):
            continue

        try:
            validate_required_columns(df)
            validate_index_is_datetime(df)

            numeric_columns = ["open", "high", "low", "close", "volume", "amount"]
            for col in numeric_columns:
                if col in df.columns:
                    if df[col].isna().all():
                        raise EmptyDataError(
                            f"股票 {symbol} 的列 {col} 全部为NaN"
                        )
            non_empty_count += 1
        except (RequiredColumnsError, EmptyDataError, ReturnTypeError) as e:
            raise ReturnDictItemError(
                f"股票 {symbol} 的返回数据验证失败：{str(e)}"
            )

    if non_empty_count == 0:
        raise EmptyDataError("所有股票返回数据均为空")


def validate_get_stock_daily_batch_params(
    symbols: Any,
    start_date: Any = None,
    end_date: Any = None,
    count: Any = None,
    adjust: Any = "qfq",
) -> Dict[str, Any]:
    """验证 get_stock_daily_batch 接口参数

    完整参数验证流程，参考 akshare 模式：

    Examples:
        >>> result = validate_get_stock_daily_batch_params(
        ...     symbols=["000001.XSHE", "600000.SH"],
        ...     start_date="2024-01-01",
        ...     end_date="2024-12-31",
        ...     adjust="qfq"
        ... )
        >>> result["symbols"]
        ['000001', '600000']
    """
    validated_symbols = validate_symbols(symbols)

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
        "symbols": validated_symbols,
        "start_date": validated_start_date,
        "end_date": validated_end_date,
        "count": validated_count,
        "adjust": validated_adjust,
    }


def validate_get_stock_daily_batch_result(result: Any) -> Dict[str, pd.DataFrame]:
    """验证 get_stock_daily_batch 接口返回结果

    Args:
        result: 接口返回结果

    Returns:
        验证通过的字典

    Raises:
        ReturnDictTypeError: 返回类型非法
        ReturnDictItemError: 某个 DataFrame 验证失败
        EmptyDataError: 所有数据都为空
    """
    result_dict = validate_return_dict(result)

    if not result_dict:
        raise EmptyDataError("返回字典为空")

    validate_return_dict_all_items(result_dict)

    return result_dict


def validate_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """验证参数（兼容性别名）

    Args:
        params: 参数字典

    Returns:
        验证通过的参数字典
    """
    return validate_get_stock_daily_batch_params(
        symbols=params.get("symbols"),
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
        count=params.get("count"),
        adjust=params.get("adjust", "qfq"),
    )


def validate_result(result: Any) -> Dict[str, pd.DataFrame]:
    """验证结果（兼容性别名）

    Args:
        result: 接口返回结果

    Returns:
        验证通过的字典
    """
    return validate_get_stock_daily_batch_result(result)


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
