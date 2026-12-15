"""Symbol utilities for index constituents and stock listing."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def get_index_constituents(index_symbol: str, date: str) -> list[str]:
    try:
        from analysis_v2.data.context import DataSourceContext

        ds = DataSourceContext.get_data_source()
        comps = ds.get_index_components(index_symbol, date)
        if isinstance(comps, pd.DataFrame) and "symbol" in comps.columns:
            return comps["symbol"].dropna().unique().tolist()
        if isinstance(comps, list):
            return comps
    except Exception as e:
        logger.warning("Cannot get index constituents: %s", e)
    return []


def get_all_stock_symbols(max_partitions: int = 3) -> list[str]:
    """Read stock symbols from the latest *max_partitions* daily partitions."""
    symbols: set[str] = set()
    try:
        from analysis_v2.core.config import MARKET_DATA_DIR

        daily_dir = Path(MARKET_DATA_DIR) / "daily" / "stock_daily"
    except Exception as exc:
        logger.warning("Cannot resolve MARKET_DATA_DIR: %s", exc)
        return []

    if not daily_dir.exists():
        return []

    # 1) Coarse parquet files directly under daily_dir (e.g. 2026.parquet)
    coarse_files = sorted(
        f for f in daily_dir.glob("*.parquet") if f.is_file() and not f.name.endswith(".tmp")
    )
    if coarse_files:
        recent_files = coarse_files[-max_partitions:] if max_partitions > 0 else coarse_files
        for p in recent_files:
            try:
                df = pd.read_parquet(p, columns=["symbol"])
                symbols.update(df["symbol"].dropna().astype(str).unique().tolist())
            except Exception as exc:
                logger.debug("Skipping unreadable parquet %s: %s", p, exc)

    # 2) Legacy Hive date=* partitions
    date_dirs = sorted(d for d in daily_dir.glob("date=*") if d.is_dir())
    recent_dirs = date_dirs[-max_partitions:] if max_partitions > 0 else date_dirs
    for dd in recent_dirs:
        for p in sorted(dd.glob("*.parquet")):
            try:
                df = pd.read_parquet(p, columns=["symbol"])
                symbols.update(df["symbol"].dropna().astype(str).unique().tolist())
            except Exception as exc:
                logger.debug("Skipping unreadable parquet %s: %s", p, exc)
    return sorted(symbols)


def get_random_symbols(n: int = 10, seed: int = 42) -> list[str]:
    all_syms = get_all_stock_symbols()
    if not all_syms:
        return []
    rng = np.random.default_rng(seed)
    chosen = rng.choice(all_syms, size=min(n, len(all_syms)), replace=False)
    return [str(s) for s in chosen]
