"""D4 R-Q4.3: 融资余额变化率因子。

margin_trading 表按日聚合 margin_balance, 计算 5d 变化率, z-score 标准化。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_margin_total(cache_root, start: str, end: str) -> pd.Series:
    

    base = cache_root / "margin_trading"
    dates = sorted(
        d.name.split("=")[1] for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pq.read_table(base / f"date={d}" / "data.parquet",
                              columns=["margin_balance"])
            df = t
            rows[d] = float(df["margin_balance"].sum())
        except Exception:
            continue
    s = pd.Series(rows).sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def compute_margin_balance_change(start: str, end: str,
                                  lookback: int = 5, z_window: int = 60,
                                  cache_root: str | None = None) -> pd.Series:
    """融资余额 5d 变化率 z-score。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    daily = _load_margin_total(root, start, end)
    pct = daily.pct_change(lookback)
    roll_mean = pct.rolling(z_window, min_periods=int(z_window * 0.3)).mean()
    roll_std = pct.rolling(z_window, min_periods=int(z_window * 0.3)).std()
    z = (pct - roll_mean) / roll_std.replace(0, np.nan)
    return z.fillna(0.0)
