"""D7 R-Q7.2: 股息率溢价因子。

股息率 - 10Y 国债, 高 → 价值低估。
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_index_valuation_panel


def _load_div_yield(start: str, end: str) -> pd.Series:
    """全市场指数 dividend_yield 中位数 (单位: 比率)."""
    df = load_index_valuation_panel(
        start, end, columns=["date", "index_code", "dividend_yield"]
    )
    if df.empty:
        return pd.Series(dtype=float)
    df = df.dropna(subset=["dividend_yield"])
    if df.empty:
        return pd.Series(dtype=float)
    df = df.drop_duplicates(subset=["date", "index_code"])
    df["date"] = pd.to_datetime(df["date"])
    s = df.groupby("date")["dividend_yield"].mean().astype(float) / 100.0
    return s.sort_index()


def compute_div_yield_premium(
    start: str, end: str, z_window: int = 252 * 3, cache_root: str | None = None
) -> pd.Series:
    """股息率 - 10Y, 高 → 加仓。

    Args:
        start/end: 日期区间 (含端点)
        z_window: 滚动分位窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    from .eyby import _load_yield

    div = _load_div_yield(start, end)
    y = _load_yield(start, end) / 100.0
    if div.empty or y.empty:
        return pd.Series(dtype=float)
    div = div.reindex(y.index).ffill()
    premium = div - y
    pct = premium.rolling(z_window, min_periods=int(z_window * 0.3)).rank(pct=True)
    return pct.fillna(0.5)
