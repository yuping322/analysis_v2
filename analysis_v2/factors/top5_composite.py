"""
Top-5 Multi-Factor Composite — FactorBase registration

Reads pre-computed composite factors from data_cache/factors/{name}/{year}/*.parquet
Registered as FactorBase for CLI discovery and FactorCache.get() access.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..core import FactorCache
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

COMPOSITE_MAP: dict[str, str] = {
    "top5_eq_raw": "Equal-weight composite, no sign correction",
    "top5_eq_full_ic": "Equal-weight, full-period sign detection",
    "top5_eq_rolling": "Equal-weight, rolling 60d walk-forward sign",
    "top5_icw_rolling": "IC-weighted, rolling sign + |IC| weight (BEST)",
}


class Top5CompositeFactor(FactorBase):
    """Loads pre-computed top-5 multi-factor composite via FactorCache.

    数据源：FactorCache.get(self.name, start, end) — 走 factor_batch 离线生成的
    data_cache/factors/{name}/ 面板，禁止 pd.read_parquet 直接遍历分区。
    """

    name = ""
    category = "composite"
    description = ""
    cross_sectional = True
    min_history = 0

    def __init__(self, name: str, description: str, **kwargs):
        super().__init__(**kwargs)
        self.name = name
        self.description = description
        self._cache = FactorCache()

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series | pd.DataFrame:
        """Single-symbol compute: pulls panel via FactorCache and slices."""
        if end_date is None:
            return pd.Series(dtype=float, name=symbol)
        dt = pd.Timestamp(end_date)
        # 拉 1 天的窗口，ffill_days=0 避免跨日填充
        panel = self._cache.get(
            self.name,
            dt.strftime("%Y-%m-%d"),
            dt.strftime("%Y-%m-%d"),
            ffill_days=0,
        )
        if panel.empty or dt not in panel.index:
            return pd.Series(np.nan, index=[dt], name=symbol)
        if symbol not in panel.columns:
            return pd.Series(np.nan, index=[dt], name=symbol)
        return pd.Series([panel.loc[dt, symbol]], index=[dt], name=symbol)

    def compute_batch(
        self, symbols: list[str], end_date=None, **kwargs
    ) -> pd.DataFrame:
        """Batch compute: pulls panel via FactorCache and reindexes to symbols."""
        if end_date is None:
            return pd.DataFrame(index=pd.DatetimeIndex([]), columns=symbols)
        dt = pd.Timestamp(end_date)
        panel = self._cache.get(
            self.name,
            dt.strftime("%Y-%m-%d"),
            dt.strftime("%Y-%m-%d"),
            ffill_days=0,
        )
        if panel.empty or dt not in panel.index:
            return pd.DataFrame(index=[dt], columns=symbols, dtype=float)
        row = panel.loc[dt]
        result = pd.DataFrame(index=[dt], columns=symbols, dtype=float)
        for sym in symbols:
            if sym in row.index:
                result.loc[dt, sym] = row[sym]
        return result


def register_top5_composites():
    for name, desc in COMPOSITE_MAP.items():
        instance = Top5CompositeFactor(name, desc)
        try:
            FactorRegistry.register(name, instance)
            logger.info("Registered top5 composite: %s", name)
        except Exception:
            logger.warning("Failed to register %s", name, exc_info=True)


register_top5_composites()
