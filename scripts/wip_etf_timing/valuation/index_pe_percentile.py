"""D7 R-Q7.1: 指数 PE 历史分位因子。

对每个 index_code, 计算其 PE 在历史窗口中的分位数 (低 → 低估 → 加仓信号)。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _load_index_pe(cache_root, start: str, end: str) -> pd.DataFrame:
    """读全市场指数 PE 转宽表 (date × index_code)。"""
    base = cache_root / "index_valuation"
    dates = sorted(
        d.name.split("=")[1] for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pd.read_parquet(base / f"date={d}" / "data.parquet",
                                columns=["index_code", "pe"])
        except Exception:
            continue
        df = t.dropna(subset=["pe"])
        df = df[df["pe"] > 0]
        if not df.empty:
            df = df.drop_duplicates("index_code")
            rows[d] = df.set_index("index_code")["pe"]
    wide = pd.DataFrame(rows).T
    wide.index = pd.to_datetime(wide.index)
    return wide


def compute_index_pe_percentile(start: str, end: str,
                                rank_window: int = 252 * 3,
                                cache_root: str | None = None) -> pd.Series:
    """全市场指数 PE 中位数在历史窗口的分位 → 日频时序, 低 → 加仓。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    wide = _load_index_pe(root, start, end)
    if wide.empty:
        return pd.Series(dtype=float)
    med = wide.median(axis=1)
    pct = med.rolling(rank_window, min_periods=int(rank_window * 0.3)).rank(pct=True)
    return pct.fillna(0.5)
