"""共享验证原语

提取自各接口验证器的通用验证函数，包括：
- 股票代码验证
- 指数代码验证
- 日期格式验证
- 日期范围验证
- 返回类型验证
- 必需列验证
- 空数据验证
- 索引类型验证
"""
from __future__ import annotations


import logging
import re
from typing import Any, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class StockCodeFormatError(Exception):
    """股票代码格式错误"""
    pass


class IndexCodeFormatError(Exception):
    """指数代码格式错误"""
    pass


class DateFormatError(Exception):
    """日期格式错误"""
    pass


class DateRangeError(Exception):
    """日期范围错误"""
    pass


class ReturnTypeError(Exception):
    """返回类型错误"""
    pass


class RequiredColumnsError(Exception):
    """必需列缺失错误"""
    pass


class EmptyDataError(Exception):
    """返回数据为空错误"""
    pass


DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

STOCK_CODE_PATTERN = re.compile(r"^(\d{6})?(\.(XSHG|XSHE|SH|SZ))?$")


def validate_symbol(symbol: Any) -> str:
    """验证并标准化股票代码

    Args:
        symbol: 股票代码

    Returns:
        标准化的股票代码 (6位数字)

    Raises:
        StockCodeFormatError: 股票代码格式非法

    Examples:
        >>> validate_symbol("000001.XSHE")
        '000001'
        >>> validate_symbol("600000.SH")
        '600000'
        >>> validate_symbol("000001")
        '000001'
    """
    if not isinstance(symbol, str):
        raise StockCodeFormatError(f"股票代码必须为字符串类型，实际：{type(symbol).__name__}")

    symbol = symbol.strip()

    if not symbol:
        raise StockCodeFormatError("股票代码不能为空")

    if "." in symbol:
        code, suffix = symbol.split(".", 1)
        suffix = suffix.upper()
        if suffix not in ("XSHG", "XSHE", "SH", "SZ"):
            raise StockCodeFormatError(f"不支持的交易所后缀：{suffix}，可选：XSHG/XSHE/SH/SZ")
        if not code.isdigit() or len(code) != 6:
            raise StockCodeFormatError(f"股票代码必须为6位数字，实际：{code}")
        return code

    if not symbol.isdigit():
        raise StockCodeFormatError(f"股票代码必须为6位数字，实际：{symbol}")

    if len(symbol) != 6:
        raise StockCodeFormatError(f"股票代码必须为6位数字，实际长度：{len(symbol)}")

    if not symbol.startswith(("0", "3", "6", "8")):
        raise StockCodeFormatError(f"股票代码必须以0/3/6/8开头，实际：{symbol}")

    return symbol


def validate_index_code(code: Any) -> str:
    """验证并标准化指数代码

    Args:
        code: 指数代码

    Returns:
        验证通过的指数代码 (6位数字)

    Raises:
        IndexCodeFormatError: 指数代码格式非法

    Examples:
        >>> validate_index_code("000001")
        '000001'
        >>> validate_index_code("399001")
        '399001'
    """
    if not isinstance(code, str):
        raise IndexCodeFormatError(f"指数代码必须为字符串类型，实际：{type(code).__name__}")

    code = code.strip()

    if not code:
        raise IndexCodeFormatError("指数代码不能为空")

    if not code.isdigit():
        raise IndexCodeFormatError(f"指数代码必须为6位数字，实际：{code}")

    if len(code) != 6:
        raise IndexCodeFormatError(f"指数代码必须为6位数字，实际长度：{len(code)}")

    return code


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
    except Exception as e:
        logger.debug("validate_date: timestamp parse failed for %s: %s", date_str, e)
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


def validate_required_columns(df: pd.DataFrame, required_columns: set) -> None:
    """验证必需列是否存在

    Args:
        df: 待验证的 DataFrame
        required_columns: 必需的列名集合

    Raises:
        RequiredColumnsError: 必需列缺失

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({"open": [1.0], "high": [2.0], "low": [1.5], "close": [2.0]})
        >>> validate_required_columns(df, {"open", "high", "low", "close"})
    """
    if df is None or (hasattr(df, 'empty') and df.empty):
        return

    missing_columns = required_columns - set(df.columns)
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
        EmptyDataError: 列 ['open', 'close'] 全部为NaN或空值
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

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({"open": [1.0]}, index=pd.to_datetime(["2024-01-01"]))
        >>> validate_index_is_datetime(df)
    """
    if df is None or (hasattr(df, 'empty') and df.empty):
        return

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ReturnTypeError(
            f"DataFrame index 必须为 pd.DatetimeIndex，实际：{type(df.index).__name__}"
        )


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=True)


# ---------------------------------------------------------------------------
# InterfaceBuilder — generates standard validate_* functions for simple interfaces
# ---------------------------------------------------------------------------

from dataclasses import dataclass
from typing import Callable, Optional as _Opt, Tuple as _Tuple


@dataclass(frozen=True)
class InterfaceBuilder:
    """Generate standard param/result validation functions for a data interface.

    Covers the most common pattern:
        params: optional symbol + optional (start_date, end_date)
        result: pd.DataFrame with required columns and DatetimeIndex

    For interfaces with custom params (lists, enums, count/adjust, etc.),
    write the param function manually and only use ``build_result_fns``.

    Usage::

        class MyError(Exception): ...

        builder = InterfaceBuilder(
            name="get_something",
            base_exception=MyError,
            required_columns=frozenset({"col_a", "col_b"}),
        )
        validate_get_something_params = builder.build_params()
        validate_get_something_result = builder.build_result()
    """

    name: str
    base_exception: type[Exception]
    required_columns: frozenset[str] | None = None
    nan_check_columns: _Tuple[str, ...] | None = None
    has_symbol: bool = True
    has_dates: bool = True
    check_datetime_index: bool = True
    allow_empty_result: bool = False

    def _param_fn_name(self) -> str:
        return f"validate_{self.name}_params"

    def _result_fn_name(self) -> str:
        return f"validate_{self.name}_result"

    def build_params(
        self,
        extra_validators: Callable[[dict], dict] | None = None,
    ) -> Callable:
        """Generate ``validate_<name>_params`` function."""
        builder = self

        def validate_params_func(
            symbol: Any = None,
            start_date: Any = None,
            end_date: Any = None,
        ) -> dict:
            result: dict[str, Any] = {}
            if builder.has_symbol:
                if symbol is None:
                    raise builder.base_exception("symbol 参数不能为空")
                result["symbol"] = validate_symbol(symbol)
            if builder.has_dates:
                result["start_date"] = validate_date(start_date, "start_date")
                result["end_date"] = validate_date(end_date, "end_date")
                validate_date_range(result["start_date"], result["end_date"])
            if extra_validators:
                result = extra_validators(result)
            return result

        validate_params_func.__name__ = self._param_fn_name()
        return validate_params_func

    def build_result(self) -> Callable:
        """Generate ``validate_<name>_result`` function."""
        builder = self

        def validate_result_func(result: Any) -> pd.DataFrame:
            df = validate_return_type(result)
            if not builder.allow_empty_result and df.empty:
                raise EmptyDataError("返回数据为空")
            if builder.required_columns:
                validate_required_columns(df, builder.required_columns)
            if builder.check_datetime_index:
                validate_index_is_datetime(df)
            if builder.nan_check_columns:
                validate_not_all_nan(df, list(builder.nan_check_columns))
            elif builder.required_columns:
                validate_not_all_nan(df, list(builder.required_columns))
            return df

        validate_result_func.__name__ = self._result_fn_name()
        return validate_result_func
