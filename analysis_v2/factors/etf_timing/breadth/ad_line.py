"""D3 R-Q3.2: AD Line 累计涨跌家数因子。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_stock_daily_panel


def _load_adv_dec(start: str, end: str) -> pd.Series:
    """每日上涨-下跌家数差占上涨下跌总数比例。

    数据走 ``StoreManager.read("stock_daily", ...)`` (走 PR #20 schema 对齐),
    不再直读 parquet 分区。
    """
    df = load_stock_daily_panel(
        start, end, columns=["date", "symbol", "close", "pre_close"]
    )
    if df.empty:
        return pd.Series(dtype=float)
    df = df.drop_duplicates(subset=["date", "symbol"])
    chg = (df["close"] - df["pre_close"]) / df["pre_close"].replace(0, pd.NA)
    valid = chg.dropna()
    df = df.loc[valid.index].copy()
    df["chg"] = valid
    df["date"] = pd.to_datetime(df["date"])
    grp = df.groupby("date")["chg"]
    adv = grp.apply(lambda s: (s > 0).sum())
    dec = grp.apply(lambda s: (s < 0).sum())
    cnt = grp.size()
    out = (adv - dec) / cnt.clip(lower=1)
    return out.sort_index()


def compute_ad_line(
    start: str, end: str, z_window: int = 252, cache_root: str | None = None
) -> pd.Series:
    """AD Line 累计 z-score。

    Args:
        start/end: 日期区间 (含端点)
        z_window: 滚动 z-score 窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    daily = _load_adv_dec(start, end)
    if daily.empty:
        return pd.Series(dtype=float)
    cum = daily.cumsum()
    roll_mean = cum.rolling(z_window, min_periods=int(z_window * 0.3)).mean()
    roll_std = cum.rolling(z_window, min_periods=int(z_window * 0.3)).std()
    z = (cum - roll_mean) / roll_std.replace(0, np.nan)
    return z.fillna(0.0)
