"""D8 R-Q8.3: 美元指数 60d 趋势因子。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_usd_cny(cache_root, start: str, end: str) -> pd.Series:
    base = cache_root / "currency_exchange_rate"
    dates = sorted(
        d.name.split("=")[1] for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pd.read_parquet(base / f"date={d}" / "data.parquet",
                                columns=["usd_cny"])
            df = t.drop_duplicates()
            v = float(df["usd_cny"].iloc[0])
            if np.isfinite(v):
                rows[d] = v
        except Exception:
            continue
    s = pd.Series(rows).sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def compute_usd_index_trend(start: str, end: str, lookback: int = 60,
                            cache_root: str | None = None) -> pd.Series:
    """USD/CNY 60d 收益率 z-score 取反: 高 → 减仓 QDII。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    s = _load_usd_cny(root, start, end)
    if s.empty:
        return pd.Series(dtype=float)
    pct = s.pct_change(lookback)
    roll_mean = pct.rolling(252, min_periods=60).mean()
    roll_std = pct.rolling(252, min_periods=60).std()
    z = (pct - roll_mean) / roll_std.replace(0, np.nan)
    return (-z).fillna(0.0)
