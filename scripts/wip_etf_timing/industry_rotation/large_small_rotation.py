"""D5 R-Q5.4: 大小盘轮动因子 (HS300 vs CSI1000)。

加载两个指数的 close, 计算大小盘相对强度 ratio = HS300 / CSI1000。
然后对 ratio 做 60d 滚动 z-score。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_index_close(cache_root, ts_code: str, start: str, end: str) -> pd.Series:
    base = cache_root / "index_daily"
    dates = sorted(
        d.name.split("=")[1] for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pd.read_parquet(base / f"date={d}" / "data.parquet", columns=["index_code", "close"])
            df = t.drop_duplicates("index_code")
            sub = df[df["index_code"] == ts_code]
            if not sub.empty:
                rows[d] = float(sub["close"].iloc[0])
        except Exception:
            continue
    s = pd.Series(rows).sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def compute_large_small_rotation(start: str, end: str,
                                 hs300_code: str = "000300.SH",
                                 csi1000_code: str = "000852.SH",
                                 z_window: int = 60,
                                 cache_root: str | None = None) -> pd.Series:
    """HS300 / CSI1000 比率 60d z-score; 高 → 大盘强势。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    hs = _load_index_close(root, hs300_code, start, end)
    cs = _load_index_close(root, csi1000_code, start, end)
    ratio = hs / cs
    roll_mean = ratio.rolling(z_window, min_periods=int(z_window * 0.3)).mean()
    roll_std = ratio.rolling(z_window, min_periods=int(z_window * 0.3)).std()
    z = (ratio - roll_mean) / roll_std.replace(0, np.nan)
    return z.fillna(0.0)
