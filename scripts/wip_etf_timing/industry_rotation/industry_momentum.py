"""D5 R-Q5.2: 行业 12M-1M 动量因子。

行业过去 12 个月(剔除最近 1 个月)的累计收益, 取截面平均 → 市场级信号。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_industry_pivot(cache_root, start: str, end: str) -> pd.DataFrame:
    base = cache_root / "industry_daily"
    dates = sorted(
        d.name.split("=")[1] for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pd.read_parquet(base / f"date={d}" / "data.parquet", columns=["industry_code", "close"])
            df = t.drop_duplicates("industry_code")
            rows[d] = df.set_index("industry_code")["close"]
        except Exception:
            continue
    wide = pd.DataFrame(rows).T
    wide.index = pd.to_datetime(wide.index)
    return wide


def compute_industry_mom_12m1m(start: str, end: str,
                               long_window: int = 252, skip_window: int = 21,
                               cache_root: str | None = None) -> pd.Series:
    """行业 12M-1M 动量: 截面均值, 日频。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    wide = _load_industry_pivot(root, start, end)

    long_ret = wide / wide.shift(long_window) - 1
    short_ret = wide / wide.shift(long_window - skip_window) - 1
    mom = (long_ret - short_ret).mean(axis=1)
    return mom.fillna(0.0)
