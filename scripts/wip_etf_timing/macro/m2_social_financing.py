"""D8 R-Q8.4: M2-社融 流动性缺口因子。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_m2_yoy(cache_root, start: str, end: str) -> pd.Series:
    base = cache_root / "m2_supply"
    dates = sorted(
        d.name.split("=")[1] for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pd.read_parquet(base / f"date={d}" / "data.parquet", columns=["m2_yoy"])
            df = t.drop_duplicates()
            v = float(df["m2_yoy"].iloc[0])
            if np.isfinite(v):
                rows[d] = v
        except Exception:
            continue
    s = pd.Series(rows).sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def _load_social_yoy(cache_root, start: str, end: str) -> pd.Series:
    base = cache_root / "social_financing"
    dates = sorted(
        d.name.split("=")[1] for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pd.read_parquet(base / f"date={d}" / "data.parquet", columns=["total_yoy"])
            df = t.drop_duplicates()
            v = float(df["total_yoy"].iloc[0])
            if np.isfinite(v):
                rows[d] = v
        except Exception:
            continue
    s = pd.Series(rows).sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def compute_m2_social_financing_gap(start: str, end: str,
                                     z_window: int = 60,
                                     cache_root: str | None = None) -> pd.Series:
    """M2 同比 - 社融同比, 高 → 加仓。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    m2 = _load_m2_yoy(root, start, end)
    sf = _load_social_yoy(root, start, end)
    if m2.empty or sf.empty:
        return pd.Series(dtype=float)
    gap = (m2 - sf.reindex(m2.index).ffill()).dropna()
    roll_mean = gap.rolling(z_window, min_periods=int(z_window * 0.3)).mean()
    roll_std = gap.rolling(z_window, min_periods=int(z_window * 0.3)).std()
    z = (gap - roll_mean) / roll_std.replace(0, np.nan)
    return z.fillna(0.0)
