#!/usr/bin/env python3
"""Migration 02: Normalize turnover_rate to decimal ratio.

FINDING (2026-07-07 scan):
  turnover_rate in stock_daily has inconsistent units across sources:
  - Some sources store as permillage (e.g. 3210 → 32.10%)
  - Some as percentage (e.g. 3.21 → 3.21%)
  - Canonical: decimal ratio (0.0321 = 3.21%)

Detect logic:
  - median > 1.0 → permillage (÷10000)
  - 0.1 < median ≤ 1.0 → percentage (÷100)
  - ≤ 0.1 → already decimal ratio, skip
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from migrate_base import BaseMigration

logger = logging.getLogger("migrate.02")


class TurnoverRateUnit(BaseMigration):
    MIGRATION_ID = "02_turnover_rate_unit"
    DESCRIPTION = "Normalize turnover_rate to decimal ratio (e.g. 0.032 = 3.2%)"
    DEPENDS_ON = ["00_verify_state"]

    FIELD = "turnover_rate"

    @property
    def partition_globs(self) -> list[str]:
        return ["daily/stock_daily/date=*/data_*.parquet"]

    def detect(self, df: pd.DataFrame) -> list[str]:
        if self.FIELD not in df.columns:
            return []
        vals = df[self.FIELD].dropna()
        if len(vals) < 10:
            return []
        if (vals != 0).sum() < 5:
            return []
        median = vals.median()
        if median > 1.0:
            return [f"{self.FIELD} (permillage median={median:.4f})"]
        elif median > 0.1:
            return [f"{self.FIELD} (percent median={median:.4f})"]
        return []

    def migrate_partition(self, df: pd.DataFrame) -> pd.DataFrame:
        vals = df[self.FIELD].dropna()
        if len(vals) < 10:
            return df
        median = vals.median()
        if median > 1.0:
            df[self.FIELD] = df[self.FIELD] / 10000.0
            logger.debug("  ÷10000 (permillage→ratio)")
        elif median > 0.1:
            df[self.FIELD] = df[self.FIELD] / 100.0
            logger.debug("  ÷100 (percent→ratio)")
        return df
