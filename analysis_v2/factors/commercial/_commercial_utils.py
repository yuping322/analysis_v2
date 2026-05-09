"""
商业因子共享工具函数

集中管理跨因子文件复用的 helper，避免复制粘贴。
"""
from __future__ import annotations
from typing import Optional
import pandas as pd

from analysis_v2.core.utils import calc_ttm


def _col(df: pd.DataFrame, candidates: list[str]) -> Optional[pd.Series]:
    if df is None or df.empty:
        return None
    for col in candidates:
        if col in df.columns:
            return df[col].astype(float)
    return None


def _ttm(series: pd.Series) -> pd.Series:
    return calc_ttm(series)


def _apply_filter(result: pd.Series, end_date: Optional[str] = None, **kwargs) -> pd.Series:
    if result.empty:
        return result
    if end_date:
        result = result[result.index <= pd.Timestamp(end_date)]
    count = kwargs.get("count")
    if count is not None and count > 0:
        result = result.tail(count)
    return result
