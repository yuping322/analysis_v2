"""
Top-5 Multi-Factor Composite — FactorBase registration

Reads pre-computed composite factors from data_cache/factors/{name}/{year}/*.parquet
Registered as FactorBase for CLI discovery and FactorCache.get() access.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..core import FactorCache
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

_CACHE = Path("data_cache") / "factors"

COMPOSITE_MAP: dict[str, str] = {
    "top5_eq_raw": "Equal-weight composite, no sign correction",
    "top5_eq_full_ic": "Equal-weight, full-period sign detection",
    "top5_eq_rolling": "Equal-weight, rolling 60d walk-forward sign",
    "top5_icw_rolling": "IC-weighted, rolling sign + |IC| weight (BEST)",
}


class Top5CompositeFactor(FactorBase):
    """Reads pre-computed top-5 multi-factor composite from parquet cache."""

    name = ""
    category = "composite"
    description = ""
    cross_sectional = True
    min_history = 0

    def __init__(self, name: str, description: str, **kwargs):
        super().__init__(**kwargs)
        self.name = name
        self.description = description
        self._name_no_prefix = name.replace("top5_", "")
        self._dir = _CACHE / self._name_no_prefix

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series | pd.DataFrame:
        """Single-symbol compute: loads from parquet cache for the given date."""
        if end_date is None:
            return pd.Series(dtype=float, name=symbol)
        dt = pd.Timestamp(end_date)
        fp = self._dir / str(dt.year) / f"{self._name_no_prefix}_{dt.strftime('%Y-%m-%d')}.parquet"
        if not fp.exists():
            return pd.Series(np.nan, index=[dt], name=symbol)
        try:
            df = pd.read_parquet(fp)
        except Exception:
            return pd.Series(np.nan, index=[dt], name=symbol)
        row = df[df["symbol"] == symbol]
        if row.empty:
            return pd.Series(np.nan, index=[dt], name=symbol)
        val = row.iloc[0].get(self._name_no_prefix, np.nan)
        return pd.Series([val], index=[dt], name=symbol)

    def compute_batch(
        self, symbols: list[str], end_date=None, **kwargs
    ) -> pd.DataFrame:
        """Batch compute: loads entire parquet file for the given date."""
        if end_date is None:
            return pd.DataFrame(index=pd.DatetimeIndex([]), columns=symbols)
        dt = pd.Timestamp(end_date)
        fp = self._dir / str(dt.year) / f"{self._name_no_prefix}_{dt.strftime('%Y-%m-%d')}.parquet"
        if not fp.exists():
            return pd.DataFrame(index=[dt], columns=symbols, dtype=float)
        try:
            df = pd.read_parquet(fp)
        except Exception:
            return pd.DataFrame(index=[dt], columns=symbols, dtype=float)
        result = pd.DataFrame(index=[dt], columns=symbols, dtype=float)
        col = self._name_no_prefix
        if col in df.columns:
            val_map = df.set_index("symbol")[col].to_dict()
            for sym in symbols:
                if sym in val_map:
                    result.loc[dt, sym] = val_map[sym]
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
