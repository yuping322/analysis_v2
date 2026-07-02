"""Factor panel utilities — GA-specific panel operations.

build_factor_panel moved to analysis_v2.data.panel_loader.
This module re-exports for backward compatibility.
New code should import from analysis_v2.data.panel_loader directly.
"""

from __future__ import annotations

import logging

from analysis_v2.data.panel_loader import (
    FACTORS_TO_EXCLUDE,
    build_factor_panel,
)

logger = logging.getLogger(__name__)

__all__ = [
    "FACTORS_TO_EXCLUDE",
    "build_factor_panel",
]


def list_available_factors_in_range(
    start_date: str,
    end_date: str,
    cache_dir: str | None = None,
) -> list[str]:
    """List factor columns consistently available in a date range."""
    from pathlib import Path

    from analysis_v2.core.config import FACTOR_CACHE_DIR

    cache_root = Path(cache_dir or FACTOR_CACHE_DIR)
    col_sets = []
    for year in range(int(start_date[:4]), int(end_date[:4]) + 1):
        year_dir = cache_root / str(year)
        if not year_dir.exists():
            continue
        for date_dir in sorted(year_dir.iterdir()):
            d = date_dir.name
            if d < start_date or d > end_date:
                continue
            parquet_path = date_dir / "factors.parquet"
            if not parquet_path.exists():
                continue
            try:
                import pandas as pd

                df = pd.read_parquet(parquet_path)
                col_sets.append(set(df.columns) - FACTORS_TO_EXCLUDE)
            except Exception:
                continue
    if not col_sets:
        return []
    common = sorted(set.intersection(*col_sets))
    return common
