"""D10: ETF 横截面涨幅离散度因子。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_etf_hist_panel


def _load_etf_close_wide(start: str, end: str) -> pd.DataFrame:
    """读 etf_hist 转宽表 (date × etf_code), 值为 close。"""
    df = load_etf_hist_panel(start, end, columns=["date", "etf_code", "close"])
    if df.empty:
        return pd.DataFrame()
    df = df.drop_duplicates(subset=["date", "etf_code"])
    df["date"] = pd.to_datetime(df["date"])
    wide = df.pivot(index="date", columns="etf_code", values="close").sort_index()
    return wide


def compute_etf_dispersion(
    start: str, end: str, ret_window: int = 20, cache_root: str | None = None
) -> pd.Series:
    """ETF 横截面 20d 涨幅 std/mean。

    Args:
        start/end: 日期区间 (含端点)
        ret_window: 涨跌回看窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    wide = _load_etf_close_wide(start, end)
    if wide.empty:
        return pd.Series(dtype=float)
    ret = wide / wide.shift(ret_window) - 1
    std = ret.std(axis=1)
    mean = ret.mean(axis=1)
    disp = std / mean.abs().replace(0, np.nan)
    return disp.fillna(0.0)
