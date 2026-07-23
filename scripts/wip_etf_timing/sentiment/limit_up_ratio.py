"""D6 R-Q6.2: 涨停跌停比因子。

limit_up / max(limit_down, 1) — 高 → 投机活跃, 但 plan 中说"涨停跌停比 < 1 → 减仓"。
所以本因子值 = limit_up / (limit_up + limit_down), 范围 [0,1]。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_count(cache_root, sub: str, start: str, end: str) -> pd.Series:
    

    base = cache_root / sub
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


def compute_limit_up_ratio(start: str, end: str, ma_window: int = 5,
                            cache_root: str | None = None) -> pd.Series:
    """涨停 / (涨停 + 跌停) 5d 均值, 高 → 投机活跃。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    up = _load_count(root, "limit_up_pool", start, end)
    dn = _load_count(root, "limit_down_pool", start, end)
    s = up / (up + dn.reindex(up.index).fillna(0)).replace(0, np.nan)
    ma = s.rolling(ma_window, min_periods=1).mean()
    return ma.fillna(0.5)
