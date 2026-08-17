"""D3 R-Q3.4: 行业涨幅扩散度 (industry breadth)。

当日申万一级行业涨幅 > 0 (或 > 阈值) 的行业数 / 行业总数。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_industry_daily_panel


def _load_industry_pivot(start: str, end: str) -> pd.DataFrame:
    """读 industry_daily, 转宽表 (date × industry_code), 值为 change_pct。"""
    df = load_industry_daily_panel(
        start, end, columns=["date", "industry_code", "change_pct"]
    )
    if df.empty:
        return pd.DataFrame()
    df = df.drop_duplicates(subset=["date", "industry_code"])
    df["date"] = pd.to_datetime(df["date"])
    wide = df.pivot(
        index="date", columns="industry_code", values="change_pct"
    ).sort_index()
    return wide


def compute_industry_breadth(
    start: str, end: str, threshold: float = 0.0, cache_root: str | None = None
) -> pd.Series:
    """行业涨幅 > threshold 的占比。

    Args:
        start/end: 日期区间 (含端点)
        threshold: 涨幅阈值 (默认 0)
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    wide = _load_industry_pivot(start, end)
    if wide.empty:
        return pd.Series(dtype=float)
    above = (wide > threshold).sum(axis=1)
    total = wide.notna().sum(axis=1)
    return (above / total.replace(0, np.nan)).fillna(0.5)
