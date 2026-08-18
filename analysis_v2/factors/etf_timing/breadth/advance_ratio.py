"""D3 R-Q3.1: 5d 上涨股票占比均值因子。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_stock_daily_panel


def _load_daily_change(start: str, end: str) -> pd.Series:
    """每日上涨股票占比 (全 A)."""
    df = load_stock_daily_panel(
        start, end, columns=["date", "symbol", "close", "pre_close"]
    )
    if df.empty:
        return pd.Series(dtype=float)
    df = df.drop_duplicates(subset=["date", "symbol"])
    chg = (df["close"] - df["pre_close"]) / df["pre_close"].replace(0, np.nan)
    df = df.loc[chg.dropna().index].copy()
    df["chg"] = chg.dropna()
    df["date"] = pd.to_datetime(df["date"])
    grp = df.groupby("date")["chg"]
    out = grp.apply(lambda s: float((s > 0).sum()) / max(len(s), 1))
    return out.sort_index()


def compute_advance_ratio(
    start: str, end: str, ma_window: int = 5, cache_root: str | None = None
) -> pd.Series:
    """每日上涨占比 (全 A), 然后滚动 ma_window 日平均。

    Args:
        start/end: 日期区间 (含端点)
        ma_window: 滚动均值窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    daily = _load_daily_change(start, end)
    if daily.empty:
        return pd.Series(dtype=float)
    return daily.rolling(ma_window, min_periods=1).mean()
