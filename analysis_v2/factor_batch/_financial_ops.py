"""财务算子：TTM / YoY / QoQ / avgq / lag

输入统一为 pd.Series 季度财报序列（按 report_date 排序），
输出同索引的 TTM / 增长率 / 均值 / 滞后值。

与 ``factor_batch/_group_rolling.py`` 配合使用。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ttm(series: pd.Series) -> pd.Series:
    """Trailing Twelve Months — 滚动四季度合计。

    处理中国财报的累计值：
      - Q1 (month=3)    = 独立值
      - Q2 (month=6)    = Q1+Q2 累计
      - Q3 (month=9)    = Q1+Q2+Q3 累计
      - Q4 (month=12)   = 年报：全年累计

    算法：去累计 → rolling(4).sum()
    """
    if series is None or series.empty:
        return series
    s = series.copy()
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    is_q1 = s.index.month == 3
    discrete = s.diff()
    discrete[is_q1] = s[is_q1]
    return discrete.rolling(window=4, min_periods=4).sum()


def yoy(series: pd.Series) -> pd.Series:
    """Year-over-Year 同比增长率。

    同一季度/月份 vs 4 期前：(当期 - 同期) / |同期|。
    计算在去累计值上进行，避免累计值误导同比。
    """
    if series is None or series.empty:
        return series
    s = series.copy()
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    is_q1 = s.index.month == 3
    discrete = s.diff()
    discrete[is_q1] = s[is_q1]
    lagged = discrete.shift(4)
    denom = lagged.abs().replace(0, np.nan)
    result = (discrete - lagged) / denom
    result.index = series.index
    return result


def qoq(series: pd.Series) -> pd.Series:
    """Quarter-over-Quarter 环比增长率。

    去累计后，当前季 vs 上季的增长率。
    """
    if series is None or series.empty:
        return series
    s = series.copy()
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    is_q1 = s.index.month == 3
    discrete = s.diff()
    discrete[is_q1] = s[is_q1]
    return discrete.pct_change().replace([np.inf, -np.inf], np.nan)


def avgq(series: pd.Series, n: int = 4) -> pd.Series:
    """过去 N 个季度的去累计值均值。"""
    if series is None or series.empty:
        return series
    s = series.copy()
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    is_q1 = s.index.month == 3
    discrete = s.diff()
    discrete[is_q1] = s[is_q1]
    return discrete.rolling(window=n, min_periods=n).mean()


def lag(series: pd.Series, n: int = 1) -> pd.Series:
    """第 N 个最新季度的去累计值。

    lag=1 → 最近一期；lag=4 → 4 季前。
    """
    if series is None or series.empty:
        return series
    s = series.copy()
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    is_q1 = s.index.month == 3
    discrete = s.diff()
    discrete[is_q1] = s[is_q1]
    return discrete.shift(n - 1)
