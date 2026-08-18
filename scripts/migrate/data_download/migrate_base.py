#!/usr/bin/env python3
"""Base class for all parquet data migration scripts.

Features:
- Dry-run mode (default: True) — never writes unless --apply passed
- State tracking in data_cache/.migration_state.json
- Per-partition backup to data_cache/.migrate_backup/<run_id>/
- Idempotency via is_migrated()
- Time estimation during dry-run
- Rollback support

Usage (subclass):
    class ChangePctUnit(BaseMigration):
        MIGRATION_ID = "01_change_pct_unit"
        DESCRIPTION = "Change pct fields from % to ratio (0.01→1.0)"
        DEPENDS_ON = ["00_verify_state"]

        def detect(self, df: pd.DataFrame) -> list[str]:
            ...

        def migrate_partition(self, df: pd.DataFrame) -> pd.DataFrame:
            ...
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import shutil
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar

import pandas as pd

logger = logging.getLogger("migrate")

# ── paths ─────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parents[3]
CACHE_DIR = PROJECT_DIR / "data_cache"
MARKET_DATA_DIR = CACHE_DIR / "market_data"
STATE_FILE = CACHE_DIR / ".migration_state.json"
BACKUP_ROOT = CACHE_DIR / ".migrate_backup"

# ── data classes ──────────────────────────────────────────────────


@dataclass
class MigrationRecord:
    status: str  # "pending" | "running" | "completed" | "failed"
    completed_at: str | None = None
    files_processed: int = 0
    files_changed: int = 0
    files_failed: int = 0
    error: str | None = None


@dataclass
class MigrationState:
    version: int = 1
    migrations: dict[str, MigrationRecord] = field(default_factory=dict)
    backup_dir: str | None = None
    completed_order: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "migrations": {k: asdict(v) for k, v in self.migrations.items()},
            "backup_dir": self.backup_dir,
            "completed_order": self.completed_order,
        }

    @classmethod
    def from_dict(cls, d: dict) -> MigrationState:
        state = cls(version=d.get("version", 1), backup_dir=d.get("backup_dir"))
        for mid, rec in d.get("migrations", {}).items():
            state.migrations[mid] = MigrationRecord(**rec)
        state.completed_order = d.get("completed_order", [])
        return state


# ── state I/O ─────────────────────────────────────────────────────


def _load_state() -> MigrationState:
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE) as f:
                return MigrationState.from_dict(json.load(f))
        except Exception:
            logger.warning("corrupted state file, starting fresh")
    return MigrationState()


def _save_state(state: MigrationState) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state.to_dict(), f, indent=2, ensure_ascii=False)


# ── base class ────────────────────────────────────────────────────


class BaseMigration(ABC):
    """Inherit this for every migration script. 70% boilerplate, 30% custom logic."""

    MIGRATION_ID: ClassVar[str] = ""
    DESCRIPTION: ClassVar[str] = ""
    DEPENDS_ON: ClassVar[list[str]] = []

    # ── subclasses override these ──────────────────────────────────

    @abstractmethod
    def detect(self, df: pd.DataFrame) -> list[str]:
        """Return list of column names that need migration in this partition.

        Subclass must implement. Return [] if already migrated.
        """

    @abstractmethod
    def migrate_partition(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply migration to a single partition's DataFrame.

        Subclass must implement. Return the migrated DataFrame.
        """

    # ── subclasses MAY override these ─────────────────────────────

    @property
    def table_paths(self) -> list[Path]:
        """Return paths to all table directories this migration touches.

        Default: walks MARKET_DATA_DIR / "daily" for all parquet sub-tables.
        Override if this migration works on a different layer.
        """
        return sorted(MARKET_DATA_DIR.rglob("**/*.parquet"))

    @property
    def partition_globs(self) -> list[str]:
        """Glob patterns for partitions (relative to MARKET_DATA_DIR / layer).

        Override e.g. ['daily/stock_daily/*/data_*.parquet', ...]
        """
        raise NotImplementedError

    # ── execution ──────────────────────────────────────────────────

    def run(self, apply: bool = False) -> int:
        """Execute the migration. Returns exit code (0=ok, 1=partial, 2=failed)."""
        self._setup_logging()
        logger.info("=" * 60)
        logger.info("Migration: %s  —  %s", self.MIGRATION_ID, self.DESCRIPTION)
        logger.info("Mode: %s", "APPLY" if apply else "DRY-RUN (pass --apply to write)")
        if not apply:
            logger.info("Use --apply to actually write changes")
        logger.info("=" * 60)

        # 1. check dependencies
        state = _load_state()
        for dep in self.DEPENDS_ON:
            rec = state.migrations.get(dep)
            if rec is None or rec.status != "completed":
                logger.error(
                    "Dependency not satisfied: %s (status=%s)",
                    dep,
                    rec.status if rec else "missing",
                )
                return 2

        # 2. mark running
        state.migrations[self.MIGRATION_ID] = MigrationRecord(status="running")
        _save_state(state)

        # 3. backup dir
        run_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = BACKUP_ROOT / f"{run_ts}_{self.MIGRATION_ID}"
        run_id = f"{run_ts}_{self.MIGRATION_ID}"

        # 4. gather partitions
        all_files = self._gather_partitions()
        if not all_files:
            logger.warning("No partitions found — nothing to do")
            state.migrations[self.MIGRATION_ID] = MigrationRecord(
                status="completed",
                completed_at=_now_iso(),
                files_processed=0,
            )
            state.completed_order.append(self.MIGRATION_ID)
            _save_state(state)
            return 0

        logger.info("Found %d partition files", len(all_files))

        if not apply:
            # ── DRY-RUN: detect only ──
            logger.info("── DRY RUN: scanning for changes ──")
            t0 = time.time()
            changed_count = self._dry_run(all_files)
            elapsed = time.time() - t0
            logger.info(
                "Dry-run complete: %d/%d files would change  (%.1fs)",
                changed_count,
                len(all_files),
                elapsed,
            )
            if changed_count:
                logger.info("Run with --apply to execute")
            return 0

        # ── APPLY: execute ──
        backup_path.mkdir(parents=True, exist_ok=True)
        processed = changed = failed = 0
        errors: list[str] = []

        logger.info("── APPLYING migration (backup → %s) ──", backup_path)
        t0 = time.time()

        for fpath in all_files:
            try:
                df = pd.read_parquet(fpath)
                needs_migration = self.detect(df)
                if not needs_migration:
                    processed += 1
                    continue

                # backup
                rel = fpath.relative_to(CACHE_DIR)
                backup_file = backup_path / rel
                backup_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(fpath), str(backup_file))

                # migrate
                df_migrated = self.migrate_partition(df)
                df_migrated.to_parquet(fpath, index=False)
                changed += 1
                logger.debug("  ✓ %s  (%s)", fpath.name, needs_migration)

            except Exception as e:
                failed += 1
                msg = f"{fpath}: {e}"
                errors.append(msg)
                logger.error("  ✗ %s", msg)

            processed += 1

            # progress every 500
            if processed % 500 == 0:
                logger.info(
                    "  progress: %d/%d  (changed=%d failed=%d)",
                    processed,
                    len(all_files),
                    changed,
                    failed,
                )

        elapsed = time.time() - t0
        status = (
            "completed" if failed == 0 else ("partial" if changed > 0 else "failed")
        )
        record = MigrationRecord(
            status=status,
            completed_at=_now_iso(),
            files_processed=processed,
            files_changed=changed,
            files_failed=failed,
            error="; ".join(errors[:5]) if errors else None,
        )
        state.migrations[self.MIGRATION_ID] = record
        state.backup_dir = str(backup_path.relative_to(CACHE_DIR))
        if status == "completed":
            state.completed_order.append(self.MIGRATION_ID)
        _save_state(state)

        logger.info(
            "Done: %d processed, %d changed, %d failed  (%.1fs)",
            processed,
            changed,
            failed,
            elapsed,
        )
        if errors:
            logger.warning("First errors: %s", errors[:3])
        return 0 if status == "completed" else 1

    def rollback(self, run_id: str | None = None) -> int:
        """Restore from backup. If run_id is None, use latest backup for this MIGRATION_ID."""
        state = _load_state()
        rec = state.migrations.get(self.MIGRATION_ID)
        if rec is None or rec.status not in ("completed", "partial", "failed"):
            logger.error("No completed migration record for %s", self.MIGRATION_ID)
            return 2

        # find backup dir
        if run_id:
            backup_path = BACKUP_ROOT / run_id
        elif state.backup_dir:
            backup_path = CACHE_DIR / state.backup_dir
        else:
            # auto-detect latest
            candidates = sorted(BACKUP_ROOT.glob(f"*_{self.MIGRATION_ID}"))
            if not candidates:
                logger.error("No backup found for %s", self.MIGRATION_ID)
                return 2
            backup_path = candidates[-1]

        if not backup_path.exists():
            logger.error("Backup path not found: %s", backup_path)
            return 2

        logger.info("Rolling back from: %s", backup_path)
        restored = 0
        for fpath in backup_path.rglob("*.parquet"):
            rel = fpath.relative_to(backup_path)
            target = CACHE_DIR / rel
            shutil.copy2(str(fpath), str(target))
            restored += 1

        logger.info("Restored %d files", restored)
        state.migrations[self.MIGRATION_ID].status = "rolled_back"
        _save_state(state)
        return 0

    # ── helpers ────────────────────────────────────────────────────

    def _gather_partitions(self) -> list[Path]:
        """Resolve partition_globs to absolute parquet paths."""
        files = []
        for glob_pat in self.partition_globs:
            full_pattern = str(MARKET_DATA_DIR / glob_pat)
            matched = sorted(Path(MARKET_DATA_DIR).glob(glob_pat))
            files.extend(matched)
        return sorted(set(files))

    def _dry_run(self, all_files: list[Path]) -> int:
        """Scan files, report changes without writing. Returns count of files needing change."""
        changed_count = 0
        for i, fpath in enumerate(all_files):
            df = pd.read_parquet(fpath)
            needs = self.detect(df)
            if needs:
                if changed_count < 10:
                    fname = fpath.relative_to(MARKET_DATA_DIR)
                    logger.info("  WOULD CHANGE: %s  (%s)", fname, needs)
                changed_count += 1
            # progress every 1000
            if (i + 1) % 1000 == 0:
                logger.info("  scanned %d/%d ...", i + 1, len(all_files))
        return changed_count

    def _is_migrated(self, df: pd.DataFrame) -> bool:
        """Convenience: return True if detect() returns empty list."""
        return len(self.detect(df)) == 0

    @staticmethod
    def _setup_logging() -> None:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s %(message)s",
            stream=sys.stdout,
        )

    def _hash_df(self, df: pd.DataFrame) -> str:
        return hashlib.md5(pd.util.hash_pandas_object(df).values).hexdigest()


def _now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")
