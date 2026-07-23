"""D8 R-Q8.5: PMI 信号因子。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_pmi(cache_root, start: str, end: str) -> pd.Series:
    base = cache_root / "pmi_index"
    dates = sorted(
        d.name.split("=")[1] for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pd.read_parquet(base / f"date={d}" / "data.parquet",
                                columns=["pmi_manufacturing"])
            df = t.drop_duplicates()
            v = float(df["pmi_manufacturing"].iloc[0])
            if np.isfinite(v):
                rows[d] = v
        except Exception:
            continue
    s = pd.Series(rows).sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def compute_pmi_signal(start: str, end: str,
                       cache_root: str | None = None) -> pd.Series:
    """PMI > 50 → 1, < 50 → -1, 缺失 → 0; 重新索引到日频并 ffill。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    pmi = _load_pmi(root, start, end)
    if pmi.empty:
        return pd.Series(dtype=float)
    above = (pmi > 50).astype(float) - (pmi < 50).astype(float)
    return above.ffill().fillna(0.0)
