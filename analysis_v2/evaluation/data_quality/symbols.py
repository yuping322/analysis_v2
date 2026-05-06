"""Symbol utilities for index constituents and stock listing."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def get_index_constituents(index_symbol: str, date: str) -> List[str]:
    try:
        from analysis_v2.data import DataSourceContext
        ds = DataSourceContext.get_data_source()
        comps = ds.get_index_components(index_symbol, date)
        if isinstance(comps, pd.DataFrame) and "symbol" in comps.columns:
            return comps["symbol"].dropna().unique().tolist()
        if isinstance(comps, list):
            return comps
    except Exception as e:
        logger.warning("Cannot get index constituents: %s", e)
    return []


def get_all_stock_symbols() -> List[str]:
    symbols = set()
    try:
        from analysis_v2.core.config import MARKET_DATA_DIR
        daily_dir = Path(MARKET_DATA_DIR) / "daily" / "stock_daily"
        if daily_dir.exists():
            for p in daily_dir.glob("date=*/*.parquet"):
                df = pd.read_parquet(p, columns=["symbol"])
                symbols.update(df["symbol"].dropna().unique().tolist())
    except Exception:
        pass
    return sorted(symbols)


def get_random_symbols(n: int = 10, seed: int = 42) -> List[str]:
    all_syms = get_all_stock_symbols()
    if not all_syms:
        return []
    rng = np.random.default_rng(seed)
    chosen = rng.choice(all_syms, size=min(n, len(all_syms)), replace=False)
    return list(chosen)
