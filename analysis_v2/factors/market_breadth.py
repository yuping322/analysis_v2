"""
市场宽度因子 — 涨停计数 + HS300 宽度

因子:
    - zt_count_full_a: 全A涨停家数（当日 close >= high_limit*0.995，排除688/4/8/3开头）
    - hs300_breadth: HS300成分中收盘价≥MA20的比例 (0-1)

依赖:
    - market_data: close, high_limit
"""

from __future__ import annotations

import logging

import pandas as pd

from ..core import FactorCache
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)


def _is_old_prefix(symbol: str) -> bool:
    return symbol[:1] in ("4", "8") or (symbol[:1] == "3" and not symbol.startswith("30"))


def calc_zt_count(close: pd.Series, high_limit: pd.Series) -> int:
    valid = [c for c in close.index if c in high_limit.index
             and not c.startswith("688") and not _is_old_prefix(c)]
    if not valid:
        return 0
    c = close[valid]
    h = high_limit[valid]
    return int(((c >= h * 0.995)).sum())


@FactorRegistry.register("zt_count_full_a", aliases=["ZT_COUNT_FULL_A"])
class ZtCountFullAFactor(FactorBase):
    """全A涨停家数 — close>=high*0.995 的股票数（排除688/4/8/3前缀）"""
    name = "zt_count_full_a"
    category = "market_breadth"
    description = "全A涨停家数"
    min_history = 20
    cross_sectional = True

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs):
        cache = FactorCache()
        ohlcv = cache.load_market_panel(start_date or "2018-01-01", end_date or "2025-12-31",
                                        columns=["close", "high_limit"])
        close = ohlcv.get("close", pd.DataFrame())
        high_limit = ohlcv.get("high_limit", pd.DataFrame())
        if close.empty or high_limit.empty:
            return pd.DataFrame()
        counts = []
        for dt in close.index:
            c = close.loc[dt].dropna()
            h = high_limit.loc[dt] if dt in high_limit.index else pd.Series(dtype=float)
            counts.append({"date": dt, "zt_count": calc_zt_count(c, h)})
        result = pd.DataFrame(counts).set_index("date").sort_index()
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        return result
