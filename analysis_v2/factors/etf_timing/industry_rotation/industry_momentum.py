"""D5 R-Q5.2: 行业 12M-1M 动量因子。

行业过去 12 个月(剔除最近 1 个月)的累计收益, 取截面平均 → 市场级信号。
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_industry_daily_panel


def _load_industry_pivot(start: str, end: str) -> pd.DataFrame:
    """读 industry_daily, 转宽表 (date × industry_code), 值为 close。"""
    df = load_industry_daily_panel(
        start, end, columns=["date", "industry_code", "close"]
    )
    if df.empty:
        return pd.DataFrame()
    df = df.drop_duplicates(subset=["date", "industry_code"])
    df["date"] = pd.to_datetime(df["date"])
    wide = df.pivot(index="date", columns="industry_code", values="close").sort_index()
    return wide


def compute_industry_mom_12m1m(
    start: str,
    end: str,
    long_window: int = 252,
    skip_window: int = 21,
    cache_root: str | None = None,
) -> pd.Series:
    """行业 12M-1M 动量: 截面均值, 日频。

    Args:
        start/end: 日期区间 (含端点)
        long_window: 长窗口 (默认 252 = 12 月)
        skip_window: 跳过最近窗口 (默认 21 = 1 月)
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    wide = _load_industry_pivot(start, end)
    if wide.empty:
        return pd.Series(dtype=float)

    long_ret = wide / wide.shift(long_window) - 1
    short_ret = wide / wide.shift(long_window - skip_window) - 1
    mom = (long_ret - short_ret).mean(axis=1)
    return mom.fillna(0.0)
