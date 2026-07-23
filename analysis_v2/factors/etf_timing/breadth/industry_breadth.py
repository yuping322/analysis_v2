"""D3 R-Q3.4: 行业涨幅扩散度 (industry breadth)。

当日申万一级行业涨幅 > 0 (或 > 阈值) 的行业数 / 行业总数。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _load_industry_pivot(cache_root, start: str, end: str) -> pd.DataFrame:
    base = cache_root / "industry_daily"
    dates = sorted(
        d.name.split("=")[1]
        for d in base.iterdir()
        if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pd.read_parquet(
                base / f"date={d}" / "data.parquet",
                columns=["industry_code", "change_pct"],
            )
            df = t.drop_duplicates("industry_code")
            rows[d] = df.set_index("industry_code")["change_pct"]
        except Exception:
            continue
    wide = pd.DataFrame(rows).T
    wide.index = pd.to_datetime(wide.index)
    return wide


def compute_industry_breadth(
    start: str, end: str, threshold: float = 0.0, cache_root: str | None = None
) -> pd.Series:
    """行业涨幅 > threshold 的占比。"""
    from pathlib import Path

    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    wide = _load_industry_pivot(root, start, end)
    above = (wide > threshold).sum(axis=1)
    total = wide.notna().sum(axis=1)
    return (above / total.replace(0, np.nan)).fillna(0.5)
