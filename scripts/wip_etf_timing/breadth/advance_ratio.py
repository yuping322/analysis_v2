"""D3 R-Q3.1: 5d 上涨股票占比均值因子。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_daily_change(cache_root, start: str, end: str) -> pd.Series:
    """加载全 A 日 change_pct, 计算每日上涨占比。"""
    dates = sorted(
        d.name.split("=")[1]
        for d in (cache_root / "stock_daily").iterdir()
        if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    out = {}
    for d in dates:
        try:
            t = pd.read_parquet(
                cache_root / "stock_daily" / f"date={d}" / "data.parquet",
                columns=["symbol", "close", "pre_close"],
            )
        except Exception:
            continue
        df = t.drop_duplicates("symbol")
        chg = (df["close"] - df["pre_close"]) / df["pre_close"].replace(0, pd.NA)
        # 改 np.nan 避免 NAType 污染
        chg = (df["close"] - df["pre_close"]) / df["pre_close"].replace(0, np.nan)
        out[d] = float((chg > 0).sum()) / max(len(chg), 1)
    return pd.Series(out).sort_index()


def compute_advance_ratio(start: str, end: str, ma_window: int = 5,
                          cache_root: str | None = None) -> pd.Series:
    """每日上涨占比 (全 A), 然后滚动 ma_window 日平均。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    daily = _load_daily_change(root, start, end)
    ma = daily.rolling(ma_window, min_periods=1).mean()
    return ma
