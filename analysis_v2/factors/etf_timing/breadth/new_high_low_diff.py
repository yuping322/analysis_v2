"""D3 R-Q3.3: 新高新低差 (NH-NL) 因子。

对 HS300 等指数 close: 创新高股票数 - 创新低股票数。
实现: 在 20 日窗口内创新高的样本占比 - 创新低的样本占比 (此处用全 A 代理)。
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_stock_daily_panel


def _panel_close_wide(start: str, end: str) -> pd.DataFrame:
    """读全 A close 转宽表 (date × symbol)。"""
    df = load_stock_daily_panel(start, end, columns=["date", "symbol", "close"])
    if df.empty:
        return pd.DataFrame()
    df = df.drop_duplicates(subset=["date", "symbol"])
    df["date"] = pd.to_datetime(df["date"])
    wide = df.pivot(index="date", columns="symbol", values="close").sort_index()
    return wide


def compute_new_high_low_diff(
    start: str, end: str, window: int = 20, cache_root: str | None = None
) -> pd.Series:
    """NH - NL: 创新高(symbols) - 创新低(symbols) 占比, 在宽表上算。

    Args:
        start/end: 日期区间 (含端点)
        window: 滚动高低点窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    wide = _panel_close_wide(start, end)
    if wide.empty:
        return pd.Series(dtype=float)
    roll_max = wide.rolling(window, min_periods=window).max()
    roll_min = wide.rolling(window, min_periods=window).min()
    nh = (wide >= roll_max).sum(axis=1) / wide.notna().sum(axis=1).replace(0, pd.NA)
    nl = (wide <= roll_min).sum(axis=1) / wide.notna().sum(axis=1).replace(0, pd.NA)
    return (nh - nl).fillna(0.0)
