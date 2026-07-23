"""D5 R-Q5.1: 行业 Mansfield RS 因子。

行业相对强弱: 行业 240d 涨幅 / 基准(全行业平均)240d 涨幅, 然后取截面 z-score 平均。
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


def _load_industry_pivot(cache_root, start: str, end: str) -> pd.DataFrame:
    from .industry_momentum import _load_industry_pivot
    return _load_industry_pivot(cache_root, start, end)


def compute_industry_mansfield_rs(start: str, end: str,
                                  window: int = 240,
                                  cache_root: str | None = None) -> pd.Series:
    """截面 Mansfield RS: 每行业相对强弱 → 取平均 → 日频时序。"""
    from pathlib import Path
    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    wide = _load_industry_pivot(root, start, end)
    ret = wide / wide.shift(window) - 1
    avg = ret.mean(axis=1)
    rs = ret.sub(avg, axis=0)
    z = rs.sub(rs.mean(axis=1), axis=0).div(rs.std(axis=1).replace(0, np.nan), axis=0)
    market_signal = z.mean(axis=1)
    return market_signal.fillna(0.0)
