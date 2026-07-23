"""D10: ETF 横截面涨幅离散度因子。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _load_etf_close_wide(cache_root, start: str, end: str) -> pd.DataFrame:
    base = cache_root / "etf_hist"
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
                base / f"date={d}" / "data.parquet", columns=["etf_code", "close"]
            )
            df = t.drop_duplicates("etf_code")
            rows[d] = df.set_index("etf_code")["close"]
        except Exception:
            continue
    wide = pd.DataFrame(rows).T
    wide.index = pd.to_datetime(wide.index)
    return wide


def compute_etf_dispersion(
    start: str, end: str, ret_window: int = 20, cache_root: str | None = None
) -> pd.Series:
    """ETF 横截面 20d 涨幅 std/mean。"""
    from pathlib import Path

    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    wide = _load_etf_close_wide(root, start, end)
    ret = wide / wide.shift(ret_window) - 1
    std = ret.std(axis=1)
    mean = ret.mean(axis=1)
    disp = std / mean.abs().replace(0, np.nan)
    return disp.fillna(0.0)
