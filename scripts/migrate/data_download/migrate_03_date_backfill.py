#!/usr/bin/env python3
"""Migration 03: Backfill None/NaT date column from folder name.

FINDING (2026-07-07 scan):
  Some partitions in stock_daily, stock_valuation, and index_daily
  have date column as None/NaT. The correct date is encoded in the
  folder name as `date=YYYY-MM-DD`.

Fix: parse date from folder path, backfill column, cast to datetime64[ns].
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from migrate_base import BaseMigration, MARKET_DATA_DIR

logger = logging.getLogger("migrate.03")

DATE_PATTERN = re.compile(r"date=(\d{4}-\d{2}-\d{2})")


class DateBackfill(BaseMigration):
    MIGRATION_ID = "03_date_backfill"
    DESCRIPTION = "Backfill None/NaT date column from folder name"
    DEPENDS_ON = ["00_verify_state"]

    @property
    def partition_globs(self) -> list[str]:
        return [
            "daily/stock_daily/date=*/data_*.parquet",
            "daily/stock_valuation/date=*/data_*.parquet",
            "daily/index_daily/date=*/data_*.parquet",
        ]

    def detect(self, df: pd.DataFrame) -> list[str]:
        if "date" not in df.columns:
            return ["date missing"]
        null_count = df["date"].isna().sum()
        if null_count > 0:
            return [f"date has {null_count} nulls"]
        if df["date"].dtype.name == "object":
            sample = df["date"].dropna().iloc[0] if len(df) > 0 else None
            return [f"date is object type (sample={sample})"]
        return []

    def migrate_partition(self, df: pd.DataFrame) -> pd.DataFrame:
        m = DATE_PATTERN.search(str(self._current_path))
        if m:
            date_val = pd.Timestamp(m.group(1))
            df = df.copy()
            df["date"] = date_val
        return df

    def _gather_partitions(self) -> list[Path]:
        files = super()._gather_partitions()
        return files

    def run(self, apply: bool = False) -> int:
        state = self._load_state_wrapped()
        self._setup_logging()
        logger.info("=" * 60)
        logger.info("Migration: %s  —  %s", self.MIGRATION_ID, self.DESCRIPTION)
        logger.info("Mode: %s", "APPLY" if apply else "DRY-RUN")
        logger.info("=" * 60)

        all_files = self._gather_partitions()
        if not all_files:
            logger.warning("No partitions found")
            self._save_completed(state, 0)
            return 0

        logger.info("Found %d partition files", len(all_files))

        if not apply:
            changed = self._dry_run(all_files)
            logger.info("Dry-run: %d/%d files would change", changed, len(all_files))
            return 0

        self._do_apply(all_files, state)
        return 0

    def _dry_run(self, all_files: list[Path]) -> int:
        changed = 0
        for i, fpath in enumerate(all_files):
            self._current_path = fpath
            df = pd.read_parquet(fpath)
            needs = self.detect(df)
            if needs:
                if changed < 10:
                    rel = fpath.relative_to(MARKET_DATA_DIR)
                    logger.info("  WOULD CHANGE: %s  (%s)", rel, needs)
                changed += 1
            if (i + 1) % 1000 == 0:
                logger.info("  scanned %d/%d ...", i + 1, len(all_files))
        return changed

    def _do_apply(self, all_files: list[Path], state) -> None:
        import datetime as dt
        import shutil

        run_ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = self._backup_root / f"{run_ts}_{self.MIGRATION_ID}"
        backup_path.mkdir(parents=True, exist_ok=True)

        processed = changed = failed = 0
        for fpath in all_files:
            try:
                self._current_path = fpath
                df = pd.read_parquet(fpath)
                needs = self.detect(df)
                if not needs:
                    processed += 1
                    continue
                rel = fpath.relative_to(self._cache_dir)
                backup_file = backup_path / rel
                backup_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(fpath), str(backup_file))
                df_migrated = self.migrate_partition(df)
                df_migrated.to_parquet(fpath, index=False)
                changed += 1
            except Exception as e:
                failed += 1
                logger.error("  ✗ %s: %s", fpath.name, e)
            processed += 1

        logger.info("Done: %d processed, %d changed, %d failed", processed, changed, failed)

    @property
    def _cache_dir(self):  # noqa
        from migrate_base import CACHE_DIR
        return CACHE_DIR

    @property
    def _backup_root(self):  # noqa
        from migrate_base import BACKUP_ROOT
        return BACKUP_ROOT

    def _load_state_wrapped(self):  # noqa
        from migrate_base import _load_state
        return _load_state()

    def _save_completed(self, state, processed: int):  # noqa
        import datetime
        from migrate_base import MigrationRecord, _save_state
        state.migrations[self.MIGRATION_ID] = MigrationRecord(
            status="completed",
            completed_at=datetime.datetime.now().isoformat(timespec="seconds"),
            files_processed=processed,
        )
        _save_state(state)
