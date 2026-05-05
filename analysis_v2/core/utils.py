"""
工具函数模块
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def safe_divide(
    a: Union[pd.Series, np.ndarray, float],
    b: Union[pd.Series, np.ndarray, float],
    fill_value: float = np.nan,
    near_zero_threshold: float = 1e-12,
) -> Union[pd.Series, np.ndarray, float]:
    """
    安全除法，避免除零错误

    Args:
        a: 被除数
        b: 除数
        fill_value: 除零时的填充值
        near_zero_threshold: 近零阈值，小于此值的分母视为零

    Returns:
        计算结果，除零时返回fill_value
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        # 两个都是 Series
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)
            result = a / b_protected
            result = result.where(np.isfinite(result), fill_value)
        # a 是 Series, b 是标量
        elif isinstance(a, pd.Series) and not isinstance(b, pd.Series):
            if np.abs(b) <= near_zero_threshold:
                return pd.Series(fill_value, index=a.index, dtype=float)
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        # b 是 Series, a 是标量
        elif isinstance(b, pd.Series) and not isinstance(a, pd.Series):
            b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)
            result = a / b_protected
            result = result.where(np.isfinite(result), fill_value)
        # 涉及 ndarray
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            a_np = np.asarray(a) if not isinstance(a, np.ndarray) else a
            b_np = np.asarray(b) if not isinstance(b, np.ndarray) else b
            b_protected = np.where(np.abs(b_np) > near_zero_threshold, b_np, np.nan)
            result = np.divide(a_np, b_protected)
            result = np.where(np.isfinite(result), result, fill_value)
        # 都是标量
        else:
            if np.abs(b) <= near_zero_threshold:
                result = fill_value
            else:
                result = a / b
                if not np.isfinite(result):
                    result = fill_value
    return result


def validate_ohlcv(df: pd.DataFrame) -> bool:
    """
    验证OHLCV数据格式

    Args:
        df: 待验证的DataFrame

    Returns:
        是否包含必需的列
    """
    if df.empty:
        return False
    required_cols = {"open", "high", "low", "close", "volume"}
    df_cols = set(col.lower() for col in df.columns)
    return required_cols.issubset(df_cols)


def extract_ohlcv(df: pd.DataFrame) -> dict[str, pd.Series]:
    """
    从DataFrame提取OHLCV列（包括amount）

    自动处理列名大小写差异

    Args:
        df: 包含OHLCV数据的DataFrame

    Returns:
        包含各列的字典
    """
    result = {}
    col_map = {col.lower(): col for col in df.columns}

    for name in ["open", "high", "low", "close", "volume"]:
        if name in col_map:
            result[name] = df[col_map[name]]

    return result


def normalize_date(
    date: Union[str, pd.Timestamp, datetime, None]
) -> Optional[pd.Timestamp]:
    """
    统一日期格式

    Args:
        date: 日期字符串、Timestamp或datetime对象

    Returns:
        统一的pd.Timestamp对象
    """
    if date is None:
        return None
    try:
        return pd.Timestamp(date)
    except (ValueError, TypeError) as e:
        msg = f"无法解析日期 '{date}': {e}"
        raise ValueError(msg) from e


def normalize_date_str(
    date: Union[str, pd.Timestamp, datetime, None]
) -> str:
    """
    统一日期格式为 YYYY-MM-DD 字符串

    Args:
        date: 日期字符串、Timestamp或datetime对象

    Returns:
        YYYY-MM-DD 格式的字符串，若 date 为 None 则返回当前日期
    """
    if date is None:
        return datetime.now().strftime("%Y-%m-%d")
    ts = normalize_date(date)
    if ts is None:
        return datetime.now().strftime("%Y-%m-%d")
    return ts.strftime("%Y-%m-%d")


def normalize_chinese_date(
    date_str: Union[str, pd.DataFrame, pd.Series]
) -> Union[str, pd.DataFrame, pd.Series]:
    """
    将中文日期格式转换为标准 YYYY-MM-DD 格式

    支持格式:
        - "2026年03月份"  → "2026-03"
        - "2026年03月"    → "2026-03"
        - "2026年1月"     → "2026-01"
        - "2026年第1季度" → "2026-03"
        - "2026年第2季度" → "2026-06"
        - "2026年第3季度" → "2026-09"
        - "2026年第4季度" → "2026-12"
        - "2026-01-15"    → "2026-01-15" (保持不变)
        - "20260115"      → "2026-01-15" (保持不变)

    Args:
        date_str: 日期字符串、包含 date 列的 DataFrame 或 Series

    Returns:
        转换后的同类型对象
    """
    import re

    def _convert_single(date_val: str) -> str:
        if not isinstance(date_val, str):
            return str(date_val)

        original = date_val
        date_val = date_val.strip()

        try:
            pd.Timestamp(date_val)
            return date_val
        except Exception as e:
            logger.debug(
                "normalize_chinese_date: timestamp parse failed for %s: %s", date_val, e
            )

        patterns = [
            (
                r"^(\d{4})年第(\d)季度$",
                lambda m: f"{m.group(1)}-{int(m.group(2)) * 3:02d}",
            ),
            (
                r"^(\d{4})年第(\d+)季度$",
                lambda m: f"{m.group(1)}-{int(m.group(2)) * 3:02d}",
            ),
            (
                r"^(\d{4})年(\d{1,2})月份?$",
                lambda m: f"{m.group(1)}-{int(m.group(2)):02d}",
            ),
            (
                r"^(\d{4})年(\d{1,2})月$",
                lambda m: f"{m.group(1)}-{int(m.group(2)):02d}",
            ),
        ]

        for pattern, converter in patterns:
            m = re.match(pattern, date_val)
            if m:
                return converter(m)

        if re.match(r"^\d{8}$", date_val):
            return f"{date_val[:4]}-{date_val[4:6]}-{date_val[6:8]}"

        return original

    if isinstance(date_str, pd.DataFrame):
        df = date_str.copy()
        if "date" in df.columns:
            df["date"] = df["date"].apply(_convert_single)
        return df
    elif isinstance(date_str, pd.Series):
        return date_str.apply(_convert_single)
    else:
        return _convert_single(date_str)


def ensure_dataframe(data: Union[pd.DataFrame, pd.Series, dict]) -> pd.DataFrame:
    """
    确保返回DataFrame

    Args:
        data: 数据

    Returns:
        DataFrame
    """
    if isinstance(data, pd.DataFrame):
        return data
    elif isinstance(data, pd.Series):
        return data.to_frame()
    elif isinstance(data, dict):
        return pd.DataFrame(data)
    else:
        raise ValueError(f"Cannot convert {type(data)} to DataFrame")


def rolling_window(data: pd.Series, window: int) -> np.ndarray:
    """
    创建滚动窗口视图（不复制数据）

    Args:
        data: 数据序列
        window: 窗口大小

    Returns:
        滚动窗口数组
    """
    if len(data) < window:
        return np.array([])
    return np.lib.stride_tricks.sliding_window_view(data.values, window)


def compute_returns(prices: pd.Series, method: str = "simple") -> pd.Series:
    """
    计算收益率

    Args:
        prices: 价格序列
        method: "simple" 或 "log"

    Returns:
        收益率序列
    """
    if method == "log":
        filled = prices.ffill()
        ratio = safe_divide(filled, filled.shift(1))
        ratio = ratio.replace(0, np.nan)  # Handle log(0) = -inf
        return np.log(ratio)
    else:
        filled = prices.ffill()
        return filled.pct_change(fill_method=None)


def calc_ttm(series: pd.Series) -> pd.Series:
    """
    计算 TTM (Trailing Twelve Months)。
    专门处理中国财报的累计值逻辑（Q1, Q1+Q2, Q1+Q2+Q3, Q1+Q2+Q3+Q4）。

    算法：TTM = 当前累计值 + (上年年报值 - 上年同期累计值)

    Args:
        series: 原始财务报表序列（通常按季度报告期索引，如 03-31, 06-30...）

    Returns:
        TTM 序列
    """
    if series is None or series.empty:
        return series

    # 确保索引是日期
    series = series.copy()
    series.index = pd.to_datetime(series.index)
    series = series.sort_index()

    # 计算去累计值（每个季度的独立值）
    # 如果是 Q1 (month=3)，独立值 = 累计值
    # 否则，独立值 = 当前累计值 - 前一期累计值
    is_q1 = series.index.month == 3
    discrete = series.diff()
    discrete[is_q1] = series[is_q1]

    # TTM 是最近 4 个独立季度的和
    return discrete.rolling(window=4, min_periods=4).sum()


def cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
    """
    对截面数据进行排名（百分比排名）

    委托给 factors.preprocess 模块的统一实现。

    Args:
        df: 因子矩阵 (index=Date, columns=Symbols)

    Returns:
        百分比排名矩阵 [0, 1]
    """
    from ..factors.preprocess import cross_sectional_rank as _csr

    return _csr(df)


def trim_result(result, count):
    """Trim result to requested count (return only the last `count` rows)."""
    if count is not None and count > 0:
        return result.tail(count)
    return result


def neutralize(
    factor_df: pd.DataFrame, industry_series: pd.Series, size_df: pd.DataFrame
) -> pd.DataFrame:
    """
    因子的截面中性化（行业 + 市值对冲）

    委托给 factors.preprocess 模块的统一实现。

    Args:
        factor_df: 待中性化的因子矩阵 (index=Date, columns=Symbols)
        industry_series: 股票所属行业序列 (index=Symbols, values=IndustryName)
        size_df: 市值矩阵 (index=Date, columns=Symbols)

    Returns:
        中性化后的因子矩阵
    """
    from ..factors.preprocess import neutralize_cross_section

    return neutralize_cross_section(factor_df, industry_series, size_df)


def forward_fill_to_calendar(
    data: Union[pd.DataFrame, pd.Series],
    trading_calendar: pd.DatetimeIndex,
    ffill_limit: int = 10,
) -> Union[pd.DataFrame, pd.Series]:
    """
    将只包含交易日的数据向前填充到完整日历（含非交易日）。

    当因子的时间序列只包含交易日索引时，调用方可以使用此函数
    将结果 reindex 到包含所有日期的日历上，非交易日使用前一个
    交易日的值填充（forward-fill），避免在非交易日的查询中返回空值。

    Args:
        data: DataFrame/Series，index 为交易日 DatetimeIndex
        trading_calendar: 目标日期范围，通常来自 get_trading_calendar()
        ffill_limit: 最大连续填充天数，超过此限制的非交易日保留 NaN。
                     设为 None 表示不限制。

    Returns:
        与 input 同类型的 DataFrame/Series，index 为 trading_calendar

    示例:
        cal = data_source.get_trading_calendar("2024-01-01", "2024-12-31")
        result = forward_fill_to_calendar(factor_series, cal)
    """
    if data is None or (hasattr(data, "empty") and data.empty):
        return data
    if trading_calendar is None or len(trading_calendar) == 0:
        if isinstance(data, (pd.DataFrame, pd.Series)):
            return data.iloc[:0]
        return data

    target = pd.DatetimeIndex(trading_calendar)
    result = data.reindex(target)
    if ffill_limit is not None and ffill_limit > 0:
        result = result.ffill(limit=ffill_limit)
    elif ffill_limit is None:
        result = result.ffill()
    return result


def rename_columns_safe(df: pd.DataFrame, col_map: dict) -> pd.DataFrame:
    """
    安全重命名 DataFrame 列，只映射存在的列。

    Args:
        df: 待处理的 DataFrame
        col_map: 列名映射字典 {原列名: 新列名}

    Returns:
        重命名后的 DataFrame

    示例:
        col_map = {"日期": "date", "开盘": "open", "最高": "high"}
        df = rename_columns_safe(df, col_map)
    """
    if df is None or df.empty:
        return df
    rename_dict = {k: v for k, v in col_map.items() if k in df.columns}
    return df.rename(columns=rename_dict)


def ensure_numeric(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """
    批量将指定列转换为数值类型。

    Args:
        df: 待处理的 DataFrame
        cols: 需要转换的列名列表

    Returns:
        转换后的 DataFrame

    示例:
        df = ensure_numeric(df, ["open", "high", "low", "close"])
    """
    if df is None or df.empty:
        return df
    df = df.copy()
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def ensure_datetime_index(
    df: pd.DataFrame,
    date_col: str = "date",
    drop_col: bool = True,
) -> pd.DataFrame:
    """
    将指定列转换为 DatetimeIndex。

    Args:
        df: 待处理的 DataFrame
        date_col: 作为日期的列名，默认 "date"
        drop_col: 是否删除原日期列，默认 True

    Returns:
        以日期为索引的 DataFrame

    示例:
        df = ensure_datetime_index(df, "date")
    """
    if df is None or df.empty:
        return df
    df = df.copy()
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col)
        if drop_col and date_col in df.columns:
            df = df.drop(columns=[date_col], errors="ignore")
    df.index = pd.DatetimeIndex(df.index)
    return df.sort_index()


def keep_columns(
    df: pd.DataFrame, columns: list, fill_na: bool = False
) -> pd.DataFrame:
    """
    只保留指定的列，过滤掉其他列。

    Args:
        df: 待处理的 DataFrame
        columns: 要保留的列名列表
        fill_na: 是否用 NaN 填充不存在的列，默认 False

    Returns:
        只包含指定列的 DataFrame

    示例:
        df = keep_columns(df, ["open", "high", "low", "close", "volume"])
    """
    if df is None or df.empty:
        return df
    df = df.copy()
    if fill_na:
        for col in columns:
            if col not in df.columns:
                df[col] = np.nan
    existing_cols = [col for col in columns if col in df.columns]
    return df[existing_cols]


def merge_on_date(
    dfs: list,
    how: str = "outer",
    date_col: str = "date",
) -> pd.DataFrame:
    """
    合并多个 DataFrame，按日期列对齐。

    Args:
        dfs: DataFrame 列表
        how: 合并方式，"inner", "outer", "left", "right"
        date_col: 日期列名

    Returns:
        合并后的 DataFrame
    """
    if not dfs:
        return pd.DataFrame()
    result = dfs[0]
    for df in dfs[1:]:
        if df is None or df.empty:
            continue
        if result.empty:
            result = df
            continue
        if date_col in result.columns and date_col in df.columns:
            result = pd.merge(result, df, on=date_col, how=how)
        elif date_col in result.columns:
            result = pd.merge(result, df, left_on=date_col, right_index=True, how=how)
        elif date_col in df.columns:
            result = pd.merge(result, df, left_index=True, right_on=date_col, how=how)
        else:
            result = pd.concat([result, df], axis=1)
    return result
