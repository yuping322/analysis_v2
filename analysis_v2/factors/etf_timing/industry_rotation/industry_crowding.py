"""D5 R-Q5.3: 行业拥挤度因子。

行业拥挤度 = 短期超额交易量 × 持仓集中度 代理。
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_industry_daily_panel


def _load_industry_amount(start: str, end: str) -> pd.DataFrame:
    """读 industry_daily, 转宽表 (date × industry_code), 值为 amount。"""
    df = load_industry_daily_panel(
        start, end, columns=["date", "industry_code", "amount"]
    )
    if df.empty:
        return pd.DataFrame()
    df = df.drop_duplicates(subset=["date", "industry_code"])
    df["date"] = pd.to_datetime(df["date"])
    wide = df.pivot(index="date", columns="industry_code", values="amount").sort_index()
    return wide


def compute_industry_crowding(
    start: str,
    end: str,
    short_w: int = 5,
    long_w: int = 60,
    cache_root: str | None = None,
) -> pd.Series:
    """行业拥挤度截面均值 → 时序。

    Args:
        start/end: 日期区间 (含端点)
        short_w/long_w: 短/长滚动均值窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    wide = _load_industry_amount(start, end)
    if wide.empty:
        return pd.Series(dtype=float)
    short_avg = wide.rolling(short_w, min_periods=1).mean()
    long_avg = wide.rolling(long_w, min_periods=long_w).mean()
    ratio = short_avg / long_avg - 1
    market = ratio.mean(axis=1)
    return market.fillna(0.0)
