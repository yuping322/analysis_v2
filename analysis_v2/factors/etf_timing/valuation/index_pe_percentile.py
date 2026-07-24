"""D7 R-Q7.1: 指数 PE 历史分位因子。

对每个 index_code, 计算其 PE 在历史窗口中的分位数 (低 → 低估 → 加仓信号)。
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_index_valuation_panel


def _load_index_pe(start: str, end: str) -> pd.DataFrame:
    """读全市场指数 PE 转宽表 (date × index_code)。"""
    df = load_index_valuation_panel(start, end, columns=["date", "index_code", "pe"])
    if df.empty:
        return pd.DataFrame()
    df = df.dropna(subset=["pe"])
    df = df[df["pe"] > 0]
    if df.empty:
        return pd.DataFrame()
    df = df.drop_duplicates(subset=["date", "index_code"])
    df["date"] = pd.to_datetime(df["date"])
    wide = df.pivot(index="date", columns="index_code", values="pe").sort_index()
    return wide


def compute_index_pe_percentile(
    start: str, end: str, rank_window: int = 252 * 3, cache_root: str | None = None
) -> pd.Series:
    """全市场指数 PE 中位数在历史窗口的分位 → 日频时序, 低 → 加仓。

    Args:
        start/end: 日期区间 (含端点)
        rank_window: 滚动分位窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    wide = _load_index_pe(start, end)
    if wide.empty:
        return pd.Series(dtype=float)
    med = wide.median(axis=1)
    pct = med.rolling(rank_window, min_periods=int(rank_window * 0.3)).rank(pct=True)
    return pct.fillna(0.5)
