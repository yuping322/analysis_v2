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
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


class StockCodeFormatError(Exception):
    """股票代码格式错误"""


class IndexCodeFormatError(Exception):
    """指数代码格式错误"""


class DateFormatError(Exception):
    """日期格式错误"""


class DateRangeError(Exception):
    """日期范围错误"""


class ParameterConstraintError(Exception):
    """参数约束冲突错误"""


class ReturnValueError(Exception):
    """返回值超出合理范围错误"""


class ReturnTypeError(Exception):
    """返回类型错误"""


class RequiredColumnsError(Exception):
    """必需列缺失错误"""


class EmptyDataError(Exception):
    """返回数据为空错误"""


DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

STOCK_CODE_PATTERN = re.compile(r"^\d{6}(\.XSHG|\.XSHE)?$")

# 交易所后缀映射
_EXCHANGE_SUFFIX_MAP = {
    ".sh": ".XSHG", ".sz": ".XSHE", ".bj": ".BJ",
    ".xshg": ".XSHG", ".xshe": ".XSHE",
    ".SH": ".XSHG", ".SZ": ".XSHE", ".BJ": ".BJ",
    ".XSHG": ".XSHG", ".XSHE": ".XSHE",
}

# Sina 格式前缀映射
_SINA_PREFIX_MAP = {"sh": ".XSHG", "sz": ".XSHE", "bj": ".BJ"}

# 东方财富市场码映射
_EM_MARKET_CODE_MAP = {"1": ".XSHG", "0": ".XSHE", "116": ".HK"}

# 股票代码前缀与交易所对应关系
_STOCK_CODE_PREFIX_MAP = {
    "6": ".XSHG",  # 上海主板
    "0": ".XSHE",  # 深圳主板
    "3": ".XSHE",  # 创业板
    "8": ".BJ",    # 北京
    "4": ".BJ",    # 北交所
}

# 非法前缀
_INVALID_PREFIXES = {"1", "2", "5", "7", "9"}

MAX_COUNT = 10000


def validate_symbol(symbol: Any) -> str:
    """验证并标准化股票代码

    支持多种格式：
    - 纯数字: "600519" / "000001"
    - Sina格式: "sh600519", "sz000001", "bj8xxxxx"
    - 带点后缀: "600519.SH", "600519.XSHG", "000001.SZ", "8xxxxx.BJ"
    - 东方财富格式: "1.600519", "0.000001"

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
        >>> validate_symbol("sh600519")
        '600519'
        >>> validate_symbol("1.600519")
        '600519'
    """
    if not isinstance(symbol, str):
        raise StockCodeFormatError(f"股票代码必须为字符串类型，实际：{type(symbol).__name__}")

    original = symbol.strip()

    if not original:
        raise StockCodeFormatError("股票代码不能为空")

    # 东方财富格式: 1.600519, 0.000001, 116.00593
    if "." in original and original.split(".", 1)[0].isdigit():
        parts = original.split(".", 1)
        market_code, code = parts[0], parts[1]
        if len(code) == 6 and code.isdigit() and market_code in _EM_MARKET_CODE_MAP:
            if code[0] in _INVALID_PREFIXES:
                raise StockCodeFormatError(
                    f"股票代码首位 '{code[0]}' 非法，应以 0/3/6/8 开头"
                )
            return code

    # Sina格式: sh600519, sz000001, bj8xxxxx
    sina_match = re.match(r"^(sh|sz|bj)(\d{6})$", original, re.IGNORECASE)
    if sina_match:
        return sina_match.group(2)

    # 带点后缀: 600519.SH, 600519.XSHG, 000001.SZ, 8xxxxx.BJ
    if "." in original:
        code, suffix = original.split(".", 1)
        suffix_normalized = _EXCHANGE_SUFFIX_MAP.get(f".{suffix.lower()}")
        if suffix_normalized is None:
            raise StockCodeFormatError(
                f"不支持的交易所后缀：{suffix}，可选：XSHG/XSHE/SH/SZ/BJ"
            )
        if not code.isdigit() or len(code) != 6:
            raise StockCodeFormatError(f"股票代码必须为6位数字，实际：{code}")
        if code[0] in _INVALID_PREFIXES:
            raise StockCodeFormatError(f"股票代码首位非法，应以 0/3/6/8 开头")
        return code

    # 纯数字: 600519, 000001
    if not original.isdigit():
        raise StockCodeFormatError(f"股票代码必须为6位数字，实际：{original}")
    if len(original) != 6:
        raise StockCodeFormatError(f"股票代码必须为6位数字，实际长度：{len(original)}")
    if original[0] in _INVALID_PREFIXES:
        raise StockCodeFormatError(f"股票代码首位非法，应以 0/3/6/8 开头")
    return original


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


def validate_date(date_str: Any, param_name: str) -> str | None:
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
    start_date: str | None,
    end_date: str | None,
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
    if df is None or (hasattr(df, "empty") and df.empty):
        return

    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise RequiredColumnsError(
            f"返回数据缺少必需列：{missing_columns}，当前列：{list(df.columns)}"
        )


def validate_not_all_nan(df: pd.DataFrame, columns: list[str]) -> None:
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
    if df is None or (hasattr(df, "empty") and df.empty):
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
    if df is None or (hasattr(df, "empty") and df.empty):
        return

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ReturnTypeError(
            f"DataFrame index 必须为 pd.DatetimeIndex，实际：{type(df.index).__name__}"
        )


# =============================================================================
# 数值范围与枚举校验
# =============================================================================

def validate_count(count: Any) -> int | None:
    """验证 count 参数

    Args:
        count: 数据条数

    Returns:
        验证通过的 count 值或 None

    Raises:
        StockCodeFormatError: count 类型错误或超出范围

    Examples:
        >>> validate_count(100)
        100
        >>> validate_count(None) is None
        True
    """
    if count is None:
        return None

    if not isinstance(count, int) or isinstance(count, bool):
        raise StockCodeFormatError(
            f"count 必须为整数类型，实际：{type(count).__name__}"
        )
    if count <= 0:
        raise StockCodeFormatError(f"count 必须大于 0，实际：{count}")
    if count > MAX_COUNT:
        raise StockCodeFormatError(f"count 不能超过 {MAX_COUNT}，实际：{count}")

    return count


def validate_enum(
    value: Any,
    valid_values: frozenset[str],
    param_name: str,
    default_value: str | None = None,
) -> str:
    """验证枚举值

    Args:
        value: 待验证的值
        valid_values: 合法值集合
        param_name: 参数名称（用于错误信息）
        default_value: 默认值（当 value 为 None 或空字符串时使用）

    Returns:
        验证通过的枚举值

    Raises:
        StockCodeFormatError: 值不在合法集合中

    Examples:
        >>> validate_enum("qfq", frozenset({"qfq", "hfq", "none"}), "adjust")
        'qfq'
        >>> validate_enum(None, frozenset({"qfq", "hfq", "none"}), "adjust", "qfq")
        'qfq'
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        if default_value is not None:
            return default_value
        raise StockCodeFormatError(
            f"{param_name} 不能为空，可选值：{', '.join(sorted(valid_values))}"
        )

    if not isinstance(value, str):
        raise StockCodeFormatError(
            f"{param_name} 必须为字符串类型，实际：{type(value).__name__}"
        )

    value = value.strip().lower()
    if value not in valid_values:
        raise StockCodeFormatError(
            f"{param_name} 值非法：'{value}'，可选值：{', '.join(sorted(valid_values))}"
        )
    return value


def validate_range(
    value: Any,
    param_name: str,
    min_value: float | None = None,
    max_value: float | None = None,
    allow_none: bool = True,
) -> float | None:
    """验证数值是否在指定范围内

    Args:
        value: 待验证的值
        param_name: 参数名称
        min_value: 最小值（下限）
        max_value: 最大值（上限）
        allow_none: 是否允许 None

    Returns:
        验证通过的值或 None

    Raises:
        StockCodeFormatError: 值超出范围
    """
    if value is None:
        if allow_none:
            return None
        raise StockCodeFormatError(f"{param_name} 不能为空")

    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise StockCodeFormatError(
            f"{param_name} 必须为数值类型，实际：{type(value).__name__}"
        )

    if min_value is not None and value < min_value:
        raise StockCodeFormatError(
            f"{param_name} 值 {value} 超出范围 [{min_value}, {max_value}]"
        )
    if max_value is not None and value > max_value:
        raise StockCodeFormatError(
            f"{param_name} 值 {value} 超出范围 [{min_value}, {max_value}]"
        )

    return float(value)


# =============================================================================
# 互斥参数与列表校验
# =============================================================================

def validate_mutually_exclusive(
    param1: Any,
    param1_name: str,
    param2: Any,
    param2_name: str,
) -> None:
    """验证两个参数互斥（不能同时提供）

    Raises:
        ParameterConstraintError: 两个参数同时提供
    """
    if param1 is not None and param2 is not None:
        raise ParameterConstraintError(
            f"{param1_name} 和 {param2_name} 互斥，不能同时指定"
        )


def validate_symbols_list(
    symbols: Any,
    max_count: int = 500,
) -> list[str]:
    """验证股票代码列表

    Args:
        symbols: 股票代码列表
        max_count: 最大数量限制

    Returns:
        标准化后的股票代码列表（去重）

    Raises:
        StockCodeFormatError: 列表为空、超出最大数量、有重复
    """
    if not isinstance(symbols, (list, tuple)):
        raise StockCodeFormatError(
            f"symbols 必须为 list 类型，实际：{type(symbols).__name__}"
        )
    if not symbols:
        raise StockCodeFormatError("symbols 列表不能为空")

    if len(symbols) > max_count:
        raise StockCodeFormatError(
            f"股票数量不能超过 {max_count}，实际：{len(symbols)}"
        )

    normalized: list[str] = []
    seen: set[str] = set()

    for i, symbol in enumerate(symbols):
        try:
            code = validate_symbol(symbol)
        except Exception as e:
            raise StockCodeFormatError(
                f"symbols[{i}] '{symbol}' 解析失败：{e}"
            )
        if code in seen:
            raise StockCodeFormatError(f"列表中存在重复股票代码：{code}")
        normalized.append(code)
        seen.add(code)

    return normalized


# =============================================================================
# DataFrame 列值范围校验
# =============================================================================

def validate_dataframe_values(
    df: pd.DataFrame,
    column_ranges: dict[str, tuple[float | None, float | None]],
    allow_nan: bool = True,
) -> list[tuple[str, list[float]]]:
    """验证 DataFrame 数值列是否在合理范围内

    Args:
        df: 待验证的 DataFrame
        column_ranges: 列名到 (min, max) 范围的字典
        allow_nan: 是否允许 NaN 值

    Returns:
        违规列及违规值列表

    Raises:
        ReturnValueError: 列值超出范围
    """
    if df.empty:
        return []

    violations: list[tuple[str, list[float]]] = []
    for col, (min_val, max_val) in column_ranges.items():
        if col not in df.columns:
            continue

        if not allow_nan:
            nan_count = df[col].isna().sum()
            if nan_count > 0:
                raise ReturnValueError(
                    f"列 '{col}' 包含 {nan_count} 个 NaN 值"
                )

        if min_val is not None or max_val is not None:
            mask = pd.Series([True] * len(df), index=df.index)
            if min_val is not None:
                mask = mask & (df[col] >= min_val)
            if max_val is not None:
                mask = mask & (df[col] <= max_val)

            invalid_values = df.loc[~mask, col].tolist()
            if invalid_values:
                violations.append((col, invalid_values[:5]))

    if violations:
        col, vals = violations[0]
        min_v, max_v = column_ranges[col]
        raise ReturnValueError(
            f"列 '{col}' 包含超出范围 [{min_v}, {max_v}] 的值：{vals}"
        )

    return violations


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=True)


# ---------------------------------------------------------------------------
# InterfaceBuilder — generates standard validate_* functions for simple interfaces
# ---------------------------------------------------------------------------

from collections.abc import Callable
from dataclasses import dataclass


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
    nan_check_columns: tuple[str, ...] | None = None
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
