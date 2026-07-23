"""D7 R-Q7.2 / D8 R-Q8.1: 股债收益差 (EYBY) = 1/PE - 10Y Yield。

EYBY 高 → 股票相对债券有吸引力 → 加仓。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_yield(cache_root, start: str, end: str) -> pd.Series:
    base = cache_root / "bond_yield"
    dates = sorted(
        d.name.split("=")[1] for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pd.read_parquet(base / f"date={d}" / "data.parquet",
                                columns=["yield_cn_10y"])
            df = t.drop_duplicates()
            v = float(df["yield_cn_10y"].iloc[0])
            if np.isfinite(v):
                rows[d] = v
        except Exception:
            continue
    s = pd.Series(rows).sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def _load_pe(cache_root, start: str, end: str) -> pd.Series:
    from .index_pe_percentile import _load_index_pe
    wide = _load_index_pe(cache_root, start, end)
    if wide.empty:
        return pd.Series(dtype=float)
    return wide.median(axis=1)


def compute_eyby(start: str, end: str,
                 z_window: int = 252 * 3,
                 cache_root: str | None = None) -> pd.Series:
    """EYBY = 1/median_PE - 10Y_Yield/100, 高 → 加仓。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    pe = _load_pe(root, start, end)
    y = _load_yield(root, start, end)
    if pe.empty or y.empty:
        return pd.Series(dtype=float)
    pe = pe.reindex(y.index).ffill()
    earnings_yield = 1.0 / pe.replace(0, np.nan)
    bond_yield = y / 100.0
    eyby = (earnings_yield - bond_yield).dropna()
    pct = eyby.rolling(z_window, min_periods=int(z_window * 0.3)).rank(pct=True)
    return pct.fillna(0.5)
