#!/usr/bin/env python3
"""Migration 08: Normalize index_daily volume to 股.

FINDING (2026-07-07 scan):
  2041 index_daily partitions exist. Based on file sizes, volume is
  likely already in 股. Heuristic detect below will verify.

Canonical: 股
Detect: median in [1e4, 1e8) → hand(×100), else skip
"""

from __future__ import annotations

import logging

import pandas as pd

from migrate_base import BaseMigration

logger = logging.getLogger("migrate.08")


class IndexVolumeUnit(BaseMigration):
    MIGRATION_ID = "08_index_volume_unit"
    DESCRIPTION = "Normalize index_daily volume to 股"
    DEPENDS_ON = ["00_verify_state"]

    @property
    def partition_globs(self) -> list[str]:
        return ["daily/index_daily/date=*/data_*.parquet"]

    def detect(self, df: pd.DataFrame) -> list[str]:
        if "volume" not in df.columns:
            return []
        vals = df["volume"].dropna()
        if len(vals) < 10:
            return []
        median = vals.median()
        if 1e4 <= median < 1e8:
            return [f"volume (hand median={median:.2e})"]
        return []

    def migrate_partition(self, df: pd.DataFrame) -> pd.DataFrame:
        if "volume" not in df.columns:
            return df
        vals = df["volume"].dropna()
        if len(vals) < 10:
            return df
        median = vals.median()
        if 1e4 <= median < 1e8:
            df["volume"] = df["volume"] * 100.0
            logger.debug("  ×100 (hand→股)")
        return df
