"""D4 R-Q4.1: 北向资金 10d 累计净流入信号。

北向净流入 / 沪深 300 自由流通市值 proxy → 占比 → 标准化为仓位权重。
此处用 z-score 标准化: 高分位 = 强资金 = 加仓信号。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_north(cache_root, start: str, end: str) -> pd.Series:
    

    base = cache_root / "north_money"
    dates = sorted(
        d.name.split("=")[1] for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pd.read_parquet(base / f"date={d}" / "data.parquet")
            df = t
            if "north_net_inflow" in df.columns:
                val = float(df["north_net_inflow"].sum())
            elif "net_inflow" in df.columns:
                val = float(df["net_inflow"].sum())
            else:
                val = 0.0
            rows[d] = val
        except Exception:
            continue
    s = pd.Series(rows).sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def compute_north_money_signal(start: str, end: str,
                               lookback: int = 10, z_window: int = 252,
                               cache_root: str | None = None) -> pd.Series:
    """北向 10d 累计净流入 z-score, 高 → 强资金。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    daily = _load_north(root, start, end)
    cum = daily.rolling(lookback, min_periods=1).sum()
    roll_mean = cum.rolling(z_window, min_periods=int(z_window * 0.3)).mean()
    roll_std = cum.rolling(z_window, min_periods=int(z_window * 0.3)).std()
    z = (cum - roll_mean) / roll_std.replace(0, np.nan)
    return z.fillna(0.0)
