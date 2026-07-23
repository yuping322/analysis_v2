"""D7 R-Q7.2: 股息率溢价因子。

股息率 - 10Y 国债, 高 → 价值低估。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_div_yield(cache_root, start: str, end: str) -> pd.Series:
    base = cache_root / "index_valuation"
    dates = sorted(
        d.name.split("=")[1] for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pd.read_parquet(base / f"date={d}" / "data.parquet",
                                columns=["index_code", "dividend_yield"])
            df = t.drop_duplicates("index_code")
            df = df.dropna(subset=["dividend_yield"])
            if not df.empty:
                rows[d] = float(df["dividend_yield"].mean()) / 100.0
        except Exception:
            continue
    s = pd.Series(rows).sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def compute_div_yield_premium(start: str, end: str,
                              z_window: int = 252 * 3,
                              cache_root: str | None = None) -> pd.Series:
    """股息率 - 10Y, 高 → 加仓。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    from .eyby import _load_yield
    div = _load_div_yield(root, start, end)
    y = _load_yield(root, start, end) / 100.0
    if div.empty or y.empty:
        return pd.Series(dtype=float)
    div = div.reindex(y.index).ffill()
    premium = div - y
    pct = premium.rolling(z_window, min_periods=int(z_window * 0.3)).rank(pct=True)
    return pct.fillna(0.5)
