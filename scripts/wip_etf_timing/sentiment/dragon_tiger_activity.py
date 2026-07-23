"""D6 R-Q6.1: 龙虎榜活跃度因子。

龙虎榜每日上榜家数 5d MA / 60d MA, 高 → 机构活跃。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_dragon_count(cache_root, start: str, end: str) -> pd.Series:
    

    base = cache_root / "dragon_tiger"
    if not base.exists():
        return pd.Series(dtype=float)
    dates = sorted(
        d.name.split("=")[1] for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pd.read_parquet(base / f"date={d}" / "data.parquet")
            rows[d] = len(t.to_pandas())
        except Exception:
            continue
    s = pd.Series(rows).sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def compute_dragon_tiger_activity(start: str, end: str,
                                   short_w: int = 5, long_w: int = 60,
                                   cache_root: str | None = None) -> pd.Series:
    """龙虎榜活跃度 (5d MA / 60d MA - 1)。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    daily = _load_dragon_count(root, start, end)
    short_ma = daily.rolling(short_w, min_periods=1).mean()
    long_ma = daily.rolling(long_w, min_periods=long_w).mean()
    ratio = (short_ma / long_ma.replace(0, np.nan)) - 1
    return ratio.fillna(0.0)
