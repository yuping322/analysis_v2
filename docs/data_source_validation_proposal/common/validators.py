"""通用校验函数模块

提供所有接口校验中使用的通用校验函数，包括：
- 股票代码标准化（支持多种格式）
- 日期格式校验
- 枚举值校验
- DataFrame结构校验
- NaN值处理

股票代码支持格式（按优先级）：
1. 纯数字: "600519" → 标准化为 ("600519", ".XSHG") 基于前缀推断
2. Sina格式: "sh600519" → ("600519", ".XSHG")
3. 大写后缀: "600519.SH" → ("600519", ".XSHG")
4. 标准后缀: "600519.XSHG" → ("600519", ".XSHG")
5. 东方财富格式: "1.600519" → ("600519", ".XSHG") (市场码1=上海)
"""

import re
from datetime import datetime
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple, Union

import pandas as pd

from .constants import (
    DATE_PATTERN_STR,
    EM_MARKET_CODE_MAP,
    EXCHANGE_SUFFIX_MAP,
    INVALID_PREFIXES,
    MAX_COUNT,
    SINA_PREFIX_MAP,
    STOCK_CODE_LENGTH,
    STOCK_CODE_PREFIX_MAP,
)
from .exceptions import (
    ParameterConstraintError,
    ParameterFormatError,
    ParameterTypeError,
    ParameterValueError,
    ReturnStructureError,
    ReturnValueError,
)


# =============================================================================
# 编译的正则表达式
# =============================================================================

_DATE_PATTERN = re.compile(DATE_PATTERN_STR)

# 纯数字股票代码
_STOCK_CODE_PURE = re.compile(r"^\d{6}$")

# Sina格式: sh600519, sz000001, bj8xxxxx
_STOCK_CODE_SINA = re.compile(r"^(sh|sz|bj)(\d{6})$", re.IGNORECASE)

# 带点后缀: 600519.SH, 000001.SZ, 600519.XSHG
_STOCK_CODE_DOT_SUFFIX = re.compile(r"^(\d{6})(\.(XSHG|XSHE|SH|SZ|BJ|sh|sz|bj))?$", re.IGNORECASE)

# 东方财富格式: 1.600519, 0.000001, 116.00593
_STOCK_CODE_EM_FORMAT = re.compile(r"^(\d+)\.(\d{6})$")

# 完整股票代码（用于严格验证）
_STOCK_CODE_FULL = re.compile(r"^\d{6}(\.(XSHG|XSHE|BJ))?$", re.IGNORECASE)


# =============================================================================
# 股票代码校验与标准化
# =============================================================================

class StockCodeParseResult:
    """股票代码解析结果

    Attributes:
        code: 6位股票代码
        exchange: 交易所后缀 (.XSHG, .XSHE, .BJ)
        original: 原始输入
        format_type: 格式类型
    """

    def __init__(
        self,
        code: str,
        exchange: str,
        original: str,
        format_type: str
    ):
        self.code = code
        self.exchange = exchange
        self.original = original
        self.format_type = format_type

    def __repr__(self) -> str:
        return f"StockCodeParseResult({self.code}, {self.exchange}, {self.format_type})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StockCodeParseResult):
            return False
        return self.code == other.code and self.exchange == other.exchange

    def to_tuple(self) -> Tuple[str, str]:
        """转换为 (code, exchange) 元组"""
        return (self.code, self.exchange)

    def to_symbol(self) -> str:
        """转换为标准符号格式"""
        return f"{self.code}{self.exchange}"


def parse_stock_code(symbol: Any) -> StockCodeParseResult:
    """解析股票代码

    支持多种输入格式，自动识别并标准化：
    - 纯数字: "600519" → ("600519", ".XSHG")  # 根据前缀推断
    - Sina格式: "sh600519" → ("600519", ".XSHG")
    - 大写后缀: "600519.SH" → ("600519", ".XSHG")
    - 标准后缀: "600519.XSHG" → ("600519", ".XSHG")
    - 东方财富: "1.600519" → ("600519", ".XSHG")

    Args:
        symbol: 股票代码（任意合法格式）

    Returns:
        StockCodeParseResult 对象

    Raises:
        ParameterTypeError: symbol 不是字符串类型
        ParameterFormatError: symbol 格式无法识别

    Examples:
        >>> result = parse_stock_code("600519")
        >>> result.code
        '600519'
        >>> result.exchange
        '.XSHG'
        >>> result.format_type
        'pure_number'
    """
    # 类型检查
    if not isinstance(symbol, str):
        raise ParameterTypeError(
            param_name="symbol",
            expected_type="str",
            actual_type=type(symbol).__name__
        )

    original = symbol.strip()

    if not original:
        raise ParameterFormatError(
            param_name="symbol",
            expected_format="6位股票代码",
            actual_value="(空字符串)"
        )

    # 尝试各种格式
    # 1. 东方财富格式: 1.600519, 0.000001
    if match := _STOCK_CODE_EM_FORMAT.match(original):
        market_code = match.group(1)
        code = match.group(2)
        if market_code in EM_MARKET_CODE_MAP:
            exchange = EM_MARKET_CODE_MAP[market_code]
            return StockCodeParseResult(code, exchange, original, "em_format")
        else:
            raise ParameterFormatError(
                param_name="symbol",
                expected_format="东方财富格式 (如 1.600519, 0.000001)",
                actual_value=original
            )

    # 2. Sina格式: sh600519, sz000001, bj8xxxxx
    if match := _STOCK_CODE_SINA.match(original):
        prefix = match.group(1).lower()
        code = match.group(2)
        exchange = SINA_PREFIX_MAP[prefix]
        return StockCodeParseResult(code, exchange, original, "sina_format")

    # 3. 带点后缀: 600519.SH, 600519.XSHG, 000001.SZ
    if match := _STOCK_CODE_DOT_SUFFIX.match(original):
        code = match.group(1)
        suffix_raw = match.group(2)  # 如 ".SH" 或 ".XSHG"

        if suffix_raw is None:
            # 纯数字，需要根据前缀推断交易所
            prefix = code[0]
            if prefix in INVALID_PREFIXES:
                raise ParameterFormatError(
                    param_name="symbol",
                    expected_format="6位股票代码（首位必须是 0/1/2/3/6/8/9）",
                    actual_value=original
                )
            exchange = STOCK_CODE_PREFIX_MAP.get(prefix, ".XSHE")
            return StockCodeParseResult(code, exchange, original, "pure_number")

        suffix_lower = suffix_raw.lower()
        if suffix_lower in EXCHANGE_SUFFIX_MAP:
            exchange = EXCHANGE_SUFFIX_MAP[suffix_lower]
            return StockCodeParseResult(code, exchange, original, "dot_suffix")

    # 4. 纯数字: 600519, 000001 (已在上面处理)

    # 无法识别格式
    raise ParameterFormatError(
        param_name="symbol",
        expected_format="6位股票代码，支持格式：600519, sh600519, 600519.SH, 600519.XSHG, 1.600519",
        actual_value=original
    )


def normalize_stock_code(symbol: Any) -> str:
    """标准化股票代码为纯数字

    与 parse_stock_code 区别：此函数只返回6位纯数字代码，不返回交易所信息。

    Args:
        symbol: 股票代码（任意合法格式）

    Returns:
        6位纯数字股票代码字符串

    Raises:
        ParameterTypeError: symbol 不是字符串类型
        ParameterFormatError: symbol 格式无法识别

    Examples:
        >>> normalize_stock_code("600519.XSHG")
        '600519'
        >>> normalize_stock_code("sh600519")
        '600519'
        >>> normalize_stock_code("1.600519")
        '600519'
    """
    result = parse_stock_code(symbol)
    return result.code


def validate_stock_code(symbol: Any) -> Tuple[str, str]:
    """验证并返回标准化股票代码

    Args:
        symbol: 股票代码

    Returns:
        Tuple[str, str]: (code, exchange) 元组

    Raises:
        ParameterTypeError: 类型错误
        ParameterFormatError: 格式错误
        ParameterValueError: 值非法

    Examples:
        >>> code, exchange = validate_stock_code("600519.XSHG")
        >>> code
        '600519'
        >>> exchange
        '.XSHG'
    """
    result = parse_stock_code(symbol)

    # 额外验证：检查前缀是否合法
    if result.code[0] in INVALID_PREFIXES:
        raise ParameterValueError(
            param_name="symbol",
            message=f"股票代码首位 '{result.code[0]}' 非法",
            expected_range="首位必须是 0/1/2/3/6/8/9",
            actual_value=result.original
        )

    return result.code, result.exchange


def is_valid_stock_code_format(symbol: str) -> bool:
    """检查字符串是否为合法的股票代码格式

    Args:
        symbol: 待检查的字符串

    Returns:
        bool: 是否为合法格式

    Examples:
        >>> is_valid_stock_code_format("600519")
        True
        >>> is_valid_stock_code_format("sh600519")
        True
        >>> is_valid_stock_code_format("600519.SH")
        True
        >>> is_valid_stock_code_format("12345")
        False
        >>> is_valid_stock_code_format("abcdef")
        False
    """
    if not isinstance(symbol, str) or not symbol.strip():
        return False

    try:
        parse_stock_code(symbol)
        return True
    except (ParameterTypeError, ParameterFormatError, ParameterValueError):
        return False


# =============================================================================
# 日期校验
# =============================================================================

def validate_date_format(
    date_str: Any,
    param_name: str = "date"
) -> Optional[str]:
    """验证日期格式

    Args:
        date_str: 日期字符串或 None
        param_name: 参数名称（用于错误信息）

    Returns:
        验证通过的日期字符串或 None

    Raises:
        ParameterTypeError: date_str 不是 str 或 None 类型
        ParameterFormatError: 日期格式不符合 YYYY-MM-DD

    Examples:
        >>> validate_date_format("2024-01-01")
        '2024-01-01'
        >>> validate_date_format(None) is None
        True
    """
    if date_str is None:
        return None

    if not isinstance(date_str, str):
        raise ParameterTypeError(
            param_name=param_name,
            expected_type="str",
            actual_type=type(date_str).__name__
        )

    date_str = date_str.strip()

    if not date_str:
        return None

    # 检查格式
    if not _DATE_PATTERN.match(date_str):
        raise ParameterFormatError(
            param_name=param_name,
            expected_format="YYYY-MM-DD",
            actual_value=date_str
        )

    # 检查是否为有效日期（如 2024-02-29 在非闰年会被识别为无效）
    try:
        pd.Timestamp(date_str)
    except Exception:
        raise ParameterFormatError(
            param_name=param_name,
            expected_format="YYYY-MM-DD（有效日期）",
            actual_value=date_str
        )

    return date_str


def validate_date_range(
    start_date: Optional[str],
    end_date: Optional[str],
    allow_same_day: bool = True
) -> None:
    """验证日期范围

    Args:
        start_date: 开始日期
        end_date: 结束日期
        allow_same_day: 是否允许 start_date == end_date

    Raises:
        ParameterFormatError: 日期格式错误
        ParameterValueError: start_date > end_date

    Examples:
        >>> validate_date_range("2024-01-01", "2024-12-31")  # OK
        >>> validate_date_range("2024-12-31", "2024-01-01")
        Traceback (most recent call last):
            ParameterValueError: start_date 不能大于 end_date
    """
    parsed_start = validate_date_format(start_date, "start_date") if start_date else None
    parsed_end = validate_date_format(end_date, "end_date") if end_date else None

    if parsed_start and parsed_end:
        start_ts = pd.Timestamp(parsed_start)
        end_ts = pd.Timestamp(parsed_end)

        if allow_same_day:
            if start_ts > end_ts:
                raise ParameterValueError(
                    param_name="start_date",
                    message="start_date 不能大于 end_date",
                    expected_range="start_date <= end_date",
                    actual_value=f"{parsed_start} > {parsed_end}"
                )
        else:
            if start_ts >= end_ts:
                raise ParameterValueError(
                    param_name="start_date",
                    message="start_date 必须小于 end_date",
                    expected_range="start_date < end_date",
                    actual_value=f"{parsed_start} >= {parsed_end}"
                )


# =============================================================================
# 枚举值校验
# =============================================================================

def validate_enum(
    value: Any,
    valid_values: FrozenSet[str],
    param_name: str,
    default_value: Optional[str] = None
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
        ParameterTypeError: value 类型不是 str
        ParameterValueError: value 不在合法值集合中

    Examples:
        >>> validate_enum("qfq", frozenset({"qfq", "hfq", "none"}), "adjust")
        'qfq'
        >>> validate_enum(None, frozenset({"qfq", "hfq", "none"}), "adjust", "qfq")
        'qfq'
        >>> validate_enum("invalid", frozenset({"qfq", "hfq", "none"}), "adjust")
        Traceback (most recent call last):
            ParameterValueError: adjust 参数值非法: invalid
    """
    # 处理 None 和空字符串
    if value is None or (isinstance(value, str) and not value.strip()):
        if default_value is not None:
            return default_value
        raise ParameterValueError(
            param_name=param_name,
            message="不能为空",
            expected_range=f"可选值: {', '.join(sorted(valid_values))}",
            actual_value=value
        )

    if not isinstance(value, str):
        raise ParameterTypeError(
            param_name=param_name,
            expected_type="str",
            actual_type=type(value).__name__
        )

    value = value.strip().lower()

    if value not in valid_values:
        raise ParameterValueError(
            param_name=param_name,
            message=f"参数值非法",
            expected_range=f"可选值: {', '.join(sorted(valid_values))}",
            actual_value=value
        )

    return value


# =============================================================================
# 数值范围校验
# =============================================================================

def validate_count(count: Any) -> Optional[int]:
    """验证 count 参数

    Args:
        count: 数据条数

    Returns:
        验证通过的 count 值或 None

    Raises:
        ParameterTypeError: count 不是整数类型
        ParameterValueError: count <= 0 或 count > MAX_COUNT

    Examples:
        >>> validate_count(100)
        100
        >>> validate_count(None) is None
        True
    """
    if count is None:
        return None

    if not isinstance(count, int) or isinstance(count, bool):
        raise ParameterTypeError(
            param_name="count",
            expected_type="int",
            actual_type=type(count).__name__
        )

    if count <= 0:
        raise ParameterValueError(
            param_name="count",
            message="必须大于 0",
            expected_range="count > 0",
            actual_value=count
        )

    if count > MAX_COUNT:
        raise ParameterValueError(
            param_name="count",
            message=f"不能超过 {MAX_COUNT}",
            expected_range=f"0 < count <= {MAX_COUNT}",
            actual_value=count
        )

    return count


def validate_range(
    value: Any,
    param_name: str,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    allow_none: bool = True
) -> Optional[float]:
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
        ParameterTypeError: value 不是数值类型
        ParameterValueError: value 超出范围

    Examples:
        >>> validate_range(50.0, "turnover_rate", 0.0, 100.0)
        50.0
        >>> validate_range(-1.0, "turnover_rate", 0.0, 100.0)
        Traceback (most recent call last):
            ParameterValueError: turnover_rate 值 -1.0 超出范围 [0.0, 100.0]
    """
    if value is None:
        if allow_none:
            return None
        raise ParameterValueError(
            param_name=param_name,
            message="不能为空",
            expected_range=f"[{min_value}, {max_value}]" if min_value is not None and max_value is not None else "非空",
            actual_value=None
        )

    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ParameterTypeError(
            param_name=param_name,
            expected_type="int 或 float",
            actual_type=type(value).__name__
        )

    if min_value is not None and value < min_value:
        raise ParameterValueError(
            param_name=param_name,
            message=f"值 {value} 超出范围",
            expected_range=f"[{min_value}, {max_value}]",
            actual_value=value
        )

    if max_value is not None and value > max_value:
        raise ParameterValueError(
            param_name=param_name,
            message=f"值 {value} 超出范围",
            expected_range=f"[{min_value}, {max_value}]",
            actual_value=value
        )

    return float(value)


# =============================================================================
# DataFrame 校验
# =============================================================================

def validate_dataframe_type(result: Any, expected_type: str = "DataFrame") -> pd.DataFrame:
    """验证返回类型是否为 DataFrame

    Args:
        result: 待验证的对象
        expected_type: 期望的类型名称（用于错误信息）

    Returns:
        验证通过的 DataFrame

    Raises:
        ReturnTypeError: result 不是 pd.DataFrame 类型

    Examples:
        >>> df = pd.DataFrame({"a": [1, 2]})
        >>> validate_dataframe_type(df)
           a
        0  1
        1  2
    """
    if not isinstance(result, pd.DataFrame):
        from .exceptions import ReturnTypeError
        raise ReturnTypeError(
            expected_type="pd.DataFrame",
            actual_type=type(result).__name__
        )
    return result


def validate_required_columns(
    df: pd.DataFrame,
    required_columns: FrozenSet[str],
    param_name: str = "result"
) -> None:
    """验证 DataFrame 是否包含必需列

    Args:
        df: 待验证的 DataFrame
        required_columns: 必需列集合
        param_name: 参数名称（用于错误信息）

    Raises:
        ReturnStructureError: 缺少必需列

    Examples:
        >>> df = pd.DataFrame({"open": [1.0], "close": [2.0]})
        >>> validate_required_columns(df, frozenset({"open", "close"}))  # OK
        >>> validate_required_columns(df, frozenset({"open", "high", "low", "close"}))
        Traceback (most recent call last):
            ReturnStructureError: 缺少必需列: {'high', 'low'}
    """
    if df.empty:
        return  # 空 DataFrame 不检查列

    missing = required_columns - set(df.columns)
    if missing:
        from .exceptions import ReturnStructureError
        raise ReturnStructureError(
            message=f"缺少必需列",
            missing_columns=list(missing),
            details={"available_columns": list(df.columns)}
        )


def validate_index_type(
    df: pd.DataFrame,
    expected_index_type: type,
    param_name: str = "result"
) -> None:
    """验证 DataFrame index 类型

    Args:
        df: 待验证的 DataFrame
        expected_index_type: 期望的 Index 类型
        param_name: 参数名称

    Raises:
        ReturnStructureError: index 类型不匹配

    Examples:
        >>> df = pd.DataFrame({"a": [1]}, index=pd.to_datetime(["2024-01-01"]))
        >>> validate_index_type(df, pd.DatetimeIndex)  # OK
        >>> df2 = pd.DataFrame({"a": [1]}, index=[0])
        >>> validate_index_type(df2, pd.DatetimeIndex)
        Traceback (most recent call last):
            ReturnStructureError: index 类型错误: 期望 DatetimeIndex, 实际 Int64Index
    """
    if df.empty:
        return  # 空 DataFrame 不检查 index

    if not isinstance(df.index, expected_index_type):
        from .exceptions import ReturnStructureError
        raise ReturnStructureError(
            message=f"index 类型错误",
            expected_index_type=expected_index_type.__name__,
            actual_index_type=type(df.index).__name__
        )


def validate_not_all_nan(
    df: pd.DataFrame,
    columns: List[str],
    allow_empty: bool = True
) -> List[str]:
    """检查列是否全部为 NaN

    Args:
        df: 待验证的 DataFrame
        columns: 需要检查的列名列表
        allow_empty: 是否允许空 DataFrame

    Returns:
        全部为 NaN 的列名列表

    Raises:
        ReturnStructureError: 所有核心列全部为 NaN

    Examples:
        >>> df = pd.DataFrame({"a": [1.0, float('nan')], "b": [2.0, float('nan')]})
        >>> validate_not_all_nan(df, ["a", "b"])  # 返回空列表，不抛异常
        []
        >>> df2 = pd.DataFrame({"a": [float('nan'), float('nan')]})
        >>> validate_not_all_nan(df2, ["a"])
        ['a']
    """
    if df.empty:
        if allow_empty:
            return []
        from .exceptions import ReturnStructureError
        raise ReturnStructureError(message="返回数据为空")

    all_nan_columns = []
    for col in columns:
        if col in df.columns:
            if df[col].isna().all():
                all_nan_columns.append(col)

    if all_nan_columns:
        from .exceptions import ReturnStructureError
        raise ReturnStructureError(
            message=f"列 {all_nan_columns} 全部为 NaN 或空值",
            details={"all_nan_columns": all_nan_columns}
        )

    return all_nan_columns


def validate_dataframe_values(
    df: pd.DataFrame,
    column_ranges: Dict[str, Tuple[Optional[float], Optional[float]]],
    allow_nan: bool = True
) -> List[Tuple[str, List[float]]]:
    """验证 DataFrame 数值列是否在合理范围内

    Args:
        df: 待验证的 DataFrame
        column_ranges: 列名到 (min, max) 范围的字典
        allow_nan: 是否允许 NaN 值

    Returns:
        违规列及违规值列表

    Raises:
        ReturnValueError: 列值超出范围

    Examples:
        >>> df = pd.DataFrame({"turnover_rate": [5.0, 150.0]})
        >>> validate_dataframe_values(df, {"turnover_rate": (0.0, 100.0)})
        [('turnover_rate', [150.0])]
    """
    if df.empty:
        return []

    violations = []
    for col, (min_val, max_val) in column_ranges.items():
        if col not in df.columns:
            continue

        # 检查 NaN
        if not allow_nan:
            nan_count = df[col].isna().sum()
            if nan_count > 0:
                from .exceptions import ReturnValueError
                raise ReturnValueError(
                    column=col,
                    message=f"包含 {nan_count} 个 NaN 值",
                    expected_range=f"[{min_val}, {max_val}]" if min_val is not None and max_val is not None else "非空"
                )

        # 检查范围
        if min_val is not None or max_val is not None:
            mask = pd.Series([True] * len(df), index=df.index)

            if min_val is not None:
                mask = mask & (df[col] >= min_val)
            if max_val is not None:
                mask = mask & (df[col] <= max_val)

            invalid_values = df.loc[~mask, col].tolist()
            if invalid_values:
                violations.append((col, invalid_values))

    if violations:
        from .exceptions import ReturnValueError
        col, vals = violations[0]
        raise ReturnValueError(
            column=col,
            message=f"包含超出范围的非值",
            expected_range=f"[{min_val}, {max_val}]" if min_val is not None and max_val is not None else "有效范围",
            actual_values=vals[:5]  # 只显示前5个
        )

    return violations


# =============================================================================
# 便捷校验函数
# =============================================================================

def validate_symbols_list(
    symbols: Any,
    max_count: int = 500
) -> List[str]:
    """验证股票代码列表

    Args:
        symbols: 股票代码列表
        max_count: 最大数量限制

    Returns:
        标准化后的股票代码列表

    Raises:
        ParameterTypeError: symbols 不是列表类型
        ParameterValueError: 列表为空、超出最大数量、有重复

    Examples:
        >>> validate_symbols_list(["600519", "000001"])
        ['600519', '000001']
        >>> validate_symbols_list(["sh600519", "sz000001"])
        ['600519', '000001']
    """
    if not isinstance(symbols, (list, tuple)):
        raise ParameterTypeError(
            param_name="symbols",
            expected_type="list",
            actual_type=type(symbols).__name__
        )

    if not symbols:
        raise ParameterValueError(
            param_name="symbols",
            message="列表不能为空",
            expected_range="至少包含一个股票代码"
        )

    if len(symbols) > max_count:
        raise ParameterValueError(
            param_name="symbols",
            message=f"股票数量不能超过 {max_count}",
            expected_range=f"symbols 长度 <= {max_count}",
            actual_value=len(symbols)
        )

    normalized = []
    seen = set()

    for i, symbol in enumerate(symbols):
        try:
            code = normalize_stock_code(symbol)
        except (ParameterTypeError, ParameterFormatError, ParameterValueError) as e:
            raise ParameterValueError(
                param_name=f"symbols[{i}]",
                message=str(e),
                actual_value=symbol
            )

        if code in seen:
            raise ParameterValueError(
                param_name="symbols",
                message=f"列表中存在重复股票代码: {code}",
                actual_value=symbols
            )

        normalized.append(code)
        seen.add(code)

    return normalized


def validate_mutually_exclusive(
    param1: Any,
    param1_name: str,
    param2: Any,
    param2_name: str
) -> None:
    """验证两个参数互斥（不能同时提供）

    Args:
        param1: 第一个参数
        param1_name: 第一个参数名称
        param2: 第二个参数
        param2_name: 第二个参数名称

    Raises:
        ParameterConstraintError: 两个参数同时提供

    Examples:
        >>> validate_mutually_exclusive(100, "count", "2024-01-01", "start_date")
        Traceback (most recent call last):
            ParameterConstraintError: count 和 start_date/end_date 互斥，不能同时指定
    """
    param1_provided = param1 is not None
    param2_provided = param2 is not None

    if param1_provided and param2_provided:
        raise ParameterConstraintError(
            message=f"{param1_name} 和 {param2_name} 互斥，不能同时指定",
            conflicting_params=[param1_name, param2_name]
        )


def validate_list_elements(
    elements: Any,
    validator: Callable[[Any], Any],
    param_name: str,
    max_count: Optional[int] = None
) -> List[Any]:
    """验证列表中的每个元素

    Args:
        elements: 列表
        validator: 验证函数
        param_name: 参数名称
        max_count: 最大数量限制

    Returns:
        验证后的元素列表

    Examples:
        >>> validate_list_elements(["2024-01-01", "2024-12-31"], validate_date_format, "dates")
        ['2024-01-01', '2024-12-31']
    """
    if not isinstance(elements, (list, tuple)):
        raise ParameterTypeError(
            param_name=param_name,
            expected_type="list",
            actual_type=type(elements).__name__
        )

    if max_count and len(elements) > max_count:
        raise ParameterValueError(
            param_name=param_name,
            message=f"元素数量不能超过 {max_count}",
            expected_range=f"len({param_name}) <= {max_count}",
            actual_value=len(elements)
        )

    validated = []
    for i, elem in enumerate(elements):
        try:
            result = validator(elem)
            validated.append(result)
        except (ParameterTypeError, ParameterFormatError, ParameterValueError) as e:
            raise ParameterValueError(
                param_name=f"{param_name}[{i}]",
                message=str(e),
                actual_value=elem
            )

    return validated