"""D8 R-Q8.2: 期限利差因子 (10Y-2Y)。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_spread(cache_root, start: str, end: str) -> pd.Series:
    base = cache_root / "bond_yield"
    dates = sorted(
        d.name.split("=")[1] for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pd.read_parquet(base / f"date={d}" / "data.parquet",
                                columns=["yield_cn_spread_10_2", "yield_cn_10y", "yield_cn_2y"])
            df = t.drop_duplicates()
            v = df["yield_cn_spread_10_2"].iloc[0]
            if not np.isfinite(v):
                v = float(df["yield_cn_10y"].iloc[0]) - float(df["yield_cn_2y"].iloc[0])
            if np.isfinite(v):
                rows[d] = float(v)
        except Exception:
            continue
    s = pd.Series(rows).sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def compute_yield_term_spread(start: str, end: str,
                              z_window: int = 252,
                              cache_root: str | None = None) -> pd.Series:
    """10Y-2Y z-score, 高 → 加仓 (陡峭化)。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    s = _load_spread(root, start, end)
    if s.empty:
        return pd.Series(dtype=float)
    roll_mean = s.rolling(z_window, min_periods=int(z_window * 0.3)).mean()
    roll_std = s.rolling(z_window, min_periods=int(z_window * 0.3)).std()
    z = (s - roll_mean) / roll_std.replace(0, np.nan)
    return z.fillna(0.0)
