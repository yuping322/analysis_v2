#!/usr/bin/env python3
"""Migration 04: Add _source column where missing.

FINDING (2026-07-07 scan):
  Many partitions across all layers (daily, quarterly, snapshot, event, meta)
  lack a `_source` column to track data provenance.

Fix: add `_source` column with value "migrated_unknown" where missing.
Detection: `_source` column exists and has any non-null value.
"""

from __future__ import annotations

import logging

import pandas as pd

from migrate_base import BaseMigration

logger = logging.getLogger("migrate.04")

SOURCE_VALUE = "migrated_unknown"
SOURCE_COL = "_source"

LAYERS = [
    "daily/*/date=*/data_*.parquet",
    "quarterly/*/date=*/data_*.parquet",
    "snapshot/*/date=*/data_*.parquet",
    "event/*/date=*/data_*.parquet",
    "meta/*/data_*.parquet",
]


class SourceColumn(BaseMigration):
    MIGRATION_ID = "04_source_column"
    DESCRIPTION = f"Add `{SOURCE_COL}` column with '{SOURCE_VALUE}' where missing"
    DEPENDS_ON = ["00_verify_state"]

    @property
    def partition_globs(self) -> list[str]:
        return LAYERS

    def detect(self, df: pd.DataFrame) -> list[str]:
        if SOURCE_COL not in df.columns:
            return [f"missing {SOURCE_COL}"]
        if df[SOURCE_COL].isna().all():
            return [f"{SOURCE_COL} all null"]
        return []

    def migrate_partition(self, df: pd.DataFrame) -> pd.DataFrame:
        if SOURCE_COL not in df.columns:
            df[SOURCE_COL] = SOURCE_VALUE
        elif df[SOURCE_COL].isna().all():
            df[SOURCE_COL] = df[SOURCE_COL].fillna(SOURCE_VALUE)
        return df
