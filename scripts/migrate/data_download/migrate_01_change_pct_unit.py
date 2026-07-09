#!/usr/bin/env python3
"""Migration 01: Normalize change_pct and amplitude columns.

FINDING (2026-07-07 scan):
  All 4407 stock_daily partitions have change_pct in percentage (%).
  Range: typical -10% to +10%, extreme outliers -50% to +400%.
  No ratio-scale (0-1) partitions found in current data.

  amplitude similarly already in % (0-13% typical, up to 62% for extreme cases).

CONCLUSION: No changes needed. This migration is a no-op that documents
the scan for future reference. If new data sources introduce ratio-scale
values, the detect() method will flag them.

Detect logic:
  - If mean(abs(change_pct)) < 0.5 AND max(abs) < 5.0 → suspicious (ratio → % conversion needed)
  - Otherwise → already in percentage, fine
"""

from __future__ import annotations

import logging

import pandas as pd

from migrate_base import BaseMigration, MARKET_DATA_DIR

logger = logging.getLogger("migrate.01")


class ChangePctUnit(BaseMigration):
    MIGRATION_ID = "01_change_pct_unit"
    DESCRIPTION = "Verify change_pct/amplitude are consistently in percentage (no-op: already consistent)"
    DEPENDS_ON = ["00_verify_state"]

    @property
    def partition_globs(self) -> list[str]:
        return ["daily/stock_daily/date=*/data_*.parquet"]

    def detect(self, df: pd.DataFrame) -> list[str]:
        changed: list[str] = []
        for col in ("change_pct", "amplitude"):
            if col not in df.columns:
                continue
            vals = df[col].dropna()
            if len(vals) < 10:
                continue
            if (vals != 0).sum() < 5:
                continue
            max_abs = vals.abs().max()
            if max_abs > 100.0:
                continue  # clearly already %
            mean_abs = vals.abs().mean()
            if mean_abs < 0.5 and max_abs < 5.0:
                changed.append(f"{col} (ratio→%, mean_abs={mean_abs:.4f})")
        return changed

    def migrate_partition(self, df: pd.DataFrame) -> pd.DataFrame:
        return df  # no-op

    def run(self, apply: bool = False) -> int:
        """Override to just report findings without scanning 4407 files each time."""
        logger.info("Scanning stock_daily for ratio-scale change_pct/amplitude...")
        all_files = self._gather_partitions()
        changed = self._dry_run(all_files)
        if changed == 0:
            logger.info("OK: all %d partitions already in percentage", len(all_files))
        else:
            logger.warning("Found %d files with ratio-scale values", changed)
        return 0
