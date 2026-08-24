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


# ═══════════════════════════════════════════════════════════════
# ndarray 版财务算子（无 pandas 依赖，用于向量化因子计算）
# ═══════════════════════════════════════════════════════════════


def ttm_ndarray(
    values: np.ndarray,
    gl: np.ndarray,
    report_months: np.ndarray,
    fill_na: float = np.nan,
) -> np.ndarray:
    """TTM rolling 4Q sum for flat ndarray + group labels.

    Args:
        values: ndarray of quarterly cumulative values (flat, per row)
        gl: ndarray of group labels (same length as values)
        report_months: ndarray of report month (3/6/9/12, same length as values)
        fill_na: fill value for NaN

    Returns:
        ndarray of TTM values (same length as values)
    """
    if values is None or len(values) == 0 or np.all(np.isnan(values)):
        return values
    from .group_rolling import (
        _decumulate_quarterly,
        group_rolling_sum_n_periods,
    )

    ng = int(gl.max()) + 1 if len(gl) > 0 else 0
    decum = _decumulate_quarterly(values, gl, ng, report_months, fill_na)
    return group_rolling_sum_n_periods(decum, gl, ng, report_months, 4, 4).to_numpy(
        dtype=float
    )


def yoy_ndarray(
    values: np.ndarray,
    gl: np.ndarray,
    report_months: np.ndarray,
    fill_na: float = np.nan,
) -> np.ndarray:
    """YoY growth rate for flat ndarray + group labels.

    (current - lag_4) / |lag_4|，直接用原始累计值同比对比同一累计口径的
    去年同期（如 Q3 累计 vs 去年 Q3 累计），不做去累计——中国财报的
    累计值本身就是可比的同比基数，去累计后比较的是"单季"而非"累计"，
    与 compute() 侧的 `_calc_yoy_growth`/`_calc_yoy_growth_quarter_aware`
    参照实现（以及本文件里各 *_yoy 因子 detail 文档的公式）不一致，
    只有 Q1（无需去累计）会碰巧对上，其余季度会系统性算错
    （见 test_equivalence_financials_*.py 等的回归）。
    """
    if values is None or len(values) == 0 or np.all(np.isnan(values)):
        return values
    from .group_rolling import (
        group_ratio_change,
        group_shift_n_periods,
    )

    ng = int(gl.max()) + 1 if len(gl) > 0 else 0
    lagged = group_shift_n_periods(values, gl, ng, report_months, 4).to_numpy(
        dtype=float
    )
    return group_ratio_change(values, lagged).to_numpy(dtype=float)


def qoq_ndarray(
    values: np.ndarray,
    gl: np.ndarray,
    report_months: np.ndarray,
    fill_na: float = np.nan,
) -> np.ndarray:
    """QoQ growth rate for flat ndarray + group labels.

    decumulated_current / decumulated_lag_1 - 1
    """
    if values is None or len(values) == 0 or np.all(np.isnan(values)):
        return values
    from .group_rolling import (
        _decumulate_quarterly,
        group_ratio_change,
        group_shift_n_periods,
    )

    ng = int(gl.max()) + 1 if len(gl) > 0 else 0
    decum = _decumulate_quarterly(values, gl, ng, report_months, fill_na)
    lagged = group_shift_n_periods(decum, gl, ng, report_months, 1).to_numpy(
        dtype=float
    )
    return group_ratio_change(decum, lagged).to_numpy(dtype=float)


def lag_ndarray(
    values: np.ndarray,
    gl: np.ndarray,
    report_months: np.ndarray,
    n: int = 1,
    fill_na: float = np.nan,
) -> np.ndarray:
    """Lag N periods of decumulated values.

    n=1: 1 quarter ago
    n=4: 4 quarters ago
    """
    if values is None or len(values) == 0 or np.all(np.isnan(values)):
        return values
    from .group_rolling import (
        _decumulate_quarterly,
        group_shift_n_periods,
    )

    ng = int(gl.max()) + 1 if len(gl) > 0 else 0
    decum = _decumulate_quarterly(values, gl, ng, report_months, fill_na)
    return group_shift_n_periods(decum, gl, ng, report_months, n).to_numpy(dtype=float)
