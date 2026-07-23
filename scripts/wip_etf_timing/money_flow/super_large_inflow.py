"""D4 R-Q4.2: ETF 资金流 (代理: 全市场超大单净流入)。

对 money_flow 表按日期聚合 super_large_net_inflow (绝对值), 然后滚动均值 + z-score。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_super_large(cache_root, start: str, end: str) -> pd.Series:
    base = cache_root / "money_flow"
    dates = sorted(
        d.name.split("=")[1] for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pd.read_parquet(base / f"date={d}" / "data.parquet",
                                columns=["super_large_net_inflow"])
            df = t
            rows[d] = float(df["super_large_net_inflow"].sum())
        except Exception:
            continue
    s = pd.Series(rows).sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def compute_super_large_inflow_ratio(start: str, end: str,
                                     ma_window: int = 20, z_window: int = 252,
                                     cache_root: str | None = None) -> pd.Series:
    """超大单净流入 20d 均值 z-score。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    daily = _load_super_large(root, start, end)
    if daily.empty:
        return pd.Series(dtype=float)
    ma = daily.rolling(ma_window, min_periods=1).mean()
    roll_mean = ma.rolling(z_window, min_periods=int(z_window * 0.3)).mean()
    roll_std = ma.rolling(z_window, min_periods=int(z_window * 0.3)).std()
    z = (ma - roll_mean) / roll_std.replace(0, np.nan)
    return z.fillna(0.0)
