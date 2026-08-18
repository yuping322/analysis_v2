#!/usr/bin/env python3
"""Migration 05: Fix Beijing Stock Exchange symbol suffixes.

FINDING (2026-07-07 scan):
  Some data sources incorrectly assign BJ stocks the .SZ suffix
  (e.g. "830000.SZ" instead of "830000.BJ").

Patterns to fix:
  - "83xxxx.SZ" → "83xxxx.BJ"  (BJ main board)
  - "4xxxxx.SZ"  → "4xxxxx.BJ"  (BJ delisted/transfer)

Detection: no rows with BJ-prefix codes ending in .SZ.
"""

from __future__ import annotations

import logging
import re

import pandas as pd
from migrate_base import BaseMigration

logger = logging.getLogger("migrate.05")

# BJ stock codes start with 83 or 4 (new three board) followed by 4 digits
BJ_PATTERN = re.compile(r"^(83\d{3}|4\d{4})\.SZ$")


class BjSymbols(BaseMigration):
    MIGRATION_ID = "05_bj_symbols"
    DESCRIPTION = (
        "Fix Beijing Exchange symbols: 83xxxx.SZ → 83xxxx.BJ, 4xxxxx.SZ → 4xxxxx.BJ"
    )
    DEPENDS_ON = ["00_verify_state"]

    @property
    def partition_globs(self) -> list[str]:
        return [
            "daily/*/date=*/data_*.parquet",
            "quarterly/*/date=*/data_*.parquet",
            "snapshot/*/date=*/data_*.parquet",
            "event/*/date=*/data_*.parquet",
            "meta/*/data_*.parquet",
        ]

    def detect(self, df: pd.DataFrame) -> list[str]:
        for col in ("symbol", "ts_code", "code"):
            if col not in df.columns:
                continue
            bad_mask = df[col].astype(str).str.match(BJ_PATTERN)
            if bad_mask.any():
                count = bad_mask.sum()
                return [f"{col}: {count} BJ symbols with wrong suffix"]
        return []

    def migrate_partition(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in ("symbol", "ts_code", "code"):
            if col not in df.columns:
                continue
            mask = df[col].astype(str).str.match(BJ_PATTERN)
            if mask.any():
                df.loc[mask, col] = df.loc[mask, col].str.replace(
                    r"\.SZ$", ".BJ", regex=True
                )
                count = mask.sum()
                logger.debug("  fixed %d BJ symbols in column %s", count, col)
        return df
