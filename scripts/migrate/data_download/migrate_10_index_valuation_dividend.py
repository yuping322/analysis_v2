#!/usr/bin/env python3
"""Migration 10: Rename dv_ratio to dividend_yield in index_valuation.

FINDING (2026-07-07 scan):
  index_valuation partitions may have `dv_ratio` column which should
  be named `dividend_yield` to match the downstream compute_index_valuation
  schema.

Fix: rename `dv_ratio` → `dividend_yield` if present.
Detection: `dividend_yield` column exists and `dv_ratio` has been dropped.
"""

from __future__ import annotations

import logging

import pandas as pd

from migrate_base import BaseMigration

logger = logging.getLogger("migrate.10")


class IndexValuationDividend(BaseMigration):
    MIGRATION_ID = "10_index_valuation_dividend"
    DESCRIPTION = "Rename dv_ratio → dividend_yield in index_valuation"
    DEPENDS_ON = ["00_verify_state"]

    @property
    def partition_globs(self) -> list[str]:
        return ["daily/index_valuation/date=*/data_*.parquet"]

    def detect(self, df: pd.DataFrame) -> list[str]:
        if "dividend_yield" in df.columns and "dv_ratio" not in df.columns:
            return []
        if "dv_ratio" in df.columns and "dividend_yield" not in df.columns:
            return ["dv_ratio present, dividend_yield missing"]
        if "dv_ratio" in df.columns and "dividend_yield" in df.columns:
            return ["both dv_ratio and dividend_yield present"]
        return []

    def migrate_partition(self, df: pd.DataFrame) -> pd.DataFrame:
        if "dv_ratio" in df.columns and "dividend_yield" not in df.columns:
            df["dividend_yield"] = df["dv_ratio"]
            df = df.drop(columns=["dv_ratio"])
            logger.debug("  renamed dv_ratio → dividend_yield")
        return df
