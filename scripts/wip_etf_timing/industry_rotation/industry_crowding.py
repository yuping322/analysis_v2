"""D5 R-Q5.3: 行业拥挤度因子。

行业拥挤度 = 短期超额交易量 × 持仓集中度 代理。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_industry_amount(cache_root, start: str, end: str) -> pd.DataFrame:
    base = cache_root / "industry_daily"
    dates = sorted(
        d.name.split("=")[1] for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pd.read_parquet(base / f"date={d}" / "data.parquet", columns=["industry_code", "amount"])
            df = t.drop_duplicates("industry_code")
            rows[d] = df.set_index("industry_code")["amount"]
        except Exception:
            continue
    wide = pd.DataFrame(rows).T
    wide.index = pd.to_datetime(wide.index)
    return wide


def compute_industry_crowding(start: str, end: str,
                              short_w: int = 5, long_w: int = 60,
                              cache_root: str | None = None) -> pd.Series:
    """行业拥挤度截面均值 → 时序。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    wide = _load_industry_amount(root, start, end)
    short_avg = wide.rolling(short_w, min_periods=1).mean()
    long_avg = wide.rolling(long_w, min_periods=long_w).mean()
    ratio = short_avg / long_avg - 1
    market = ratio.mean(axis=1)
    return market.fillna(0.0)
