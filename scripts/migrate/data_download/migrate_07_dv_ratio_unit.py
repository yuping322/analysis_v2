#!/usr/bin/env python3
"""Migration 07: Normalize dv_ratio to decimal ratio.

FINDING (2026-07-07 scan):
  Cross-table scan shows stock_valuation.dv_ratio and daily_basic.dv_ratio
  are already consistent (rdiff=0.0000), so this is likely a no-op.

Canonical: decimal ratio (0.025 = 2.5%)
Detect: median > 0.5 → percentage (÷100), else skip
"""

from __future__ import annotations

import logging

import pandas as pd

from migrate_base import BaseMigration

logger = logging.getLogger("migrate.07")


class DvRatioUnit(BaseMigration):
    MIGRATION_ID = "07_dv_ratio_unit"
    DESCRIPTION = "Normalize dv_ratio to decimal ratio (0.025 = 2.5%)"
    DEPENDS_ON = ["00_verify_state"]

    @property
    def partition_globs(self) -> list[str]:
        return [
            "daily/stock_valuation/date=*/data_*.parquet",
            "daily/daily_basic/date=*/data_*.parquet",
        ]

    def detect(self, df: pd.DataFrame) -> list[str]:
        if "dv_ratio" not in df.columns:
            return []
        vals = df["dv_ratio"].dropna()
        if len(vals) < 10:
            return []
        median = vals.median()
        if median > 0.5:
            return [f"dv_ratio (percent median={median:.4f})"]
        return []

    def migrate_partition(self, df: pd.DataFrame) -> pd.DataFrame:
        if "dv_ratio" not in df.columns:
            return df
        vals = df["dv_ratio"].dropna()
        if len(vals) < 10:
            return df
        median = vals.median()
        if median > 0.5:
            df["dv_ratio"] = df["dv_ratio"] / 100.0
            logger.debug("  ÷100 (percent→ratio)")
        return df
