"""
商业因子共享工具函数

集中管理跨因子文件复用的 helper，避免复制粘贴。
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.core.fin_cache import get_col as _cached_col
from analysis_v2.core.fin_cache import get_ttm as _cached_ttm


def _col(df: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    return _cached_col(df, candidates, "commercial")


def _ttm(series: pd.Series) -> pd.Series:
    return _cached_ttm(series, "commercial")


def _apply_filter(
    result: pd.Series, end_date: str | None = None, **kwargs
) -> pd.Series:
    if result.empty:
        return result
    if end_date:
        result = result[result.index <= pd.Timestamp(end_date)]
    count = kwargs.get("count")
    if count is not None and count > 0:
        result = result.tail(count)
    return result
