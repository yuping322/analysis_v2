"""D10 R-Q10.4: A/H 折溢价因子。

A/H 溢价率高 → A 股相对 H 股高估 → 减仓信号。
此处直接用日度均值作为信号, 高 → 减仓 (取负号)。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_ah(cache_root, start: str, end: str) -> pd.Series:
    

    base = cache_root / "ah_premium"
    if not base.exists():
        return pd.Series(dtype=float)
    dates = sorted(
        d.name.split("=")[1] for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pq.read_table(base / f"date={d}" / "data.parquet",
                              columns=["premium_rate"])
            df = t
            rows[d] = float(df["premium_rate"].mean())
        except Exception:
            continue
    s = pd.Series(rows).sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def compute_ah_premium_signal(start: str, end: str,
                              z_window: int = 60,
                              cache_root: str | None = None) -> pd.Series:
    """A/H 溢价 z-score, 高 → 减仓 (取负)。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    s = _load_ah(root, start, end)
    roll_mean = s.rolling(z_window, min_periods=int(z_window * 0.3)).mean()
    roll_std = s.rolling(z_window, min_periods=int(z_window * 0.3)).std()
    z = (s - roll_mean) / roll_std.replace(0, np.nan)
    return (-z).fillna(0.0)
