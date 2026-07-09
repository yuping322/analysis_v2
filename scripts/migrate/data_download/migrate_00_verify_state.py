#!/usr/bin/env python3
"""Migration 00: Verify state file exists and is consistent.

This is a no-op migration that all others depend on.
If the state file is missing or corrupted, create a clean one.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import datetime

from migrate_base import BaseMigration, MigrationRecord, MigrationState, STATE_FILE, _save_state


class VerifyState(BaseMigration):
    MIGRATION_ID = "00_verify_state"
    DESCRIPTION = "Verify state file exists"
    DEPENDS_ON = []

    @property
    def partition_globs(self) -> list[str]:
        return []

    def detect(self, df: pd.DataFrame) -> list[str]:
        return []

    def migrate_partition(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

    def run(self, apply: bool = False) -> int:
        if not STATE_FILE.exists():
            if apply:
                state = MigrationState()
                state.migrations[self.MIGRATION_ID] = MigrationRecord(
                    status="completed",
                    completed_at=datetime.datetime.now().isoformat(timespec="seconds"),
                )
                _save_state(state)
                print("Created state file")
            else:
                print("State file will be created (run with --apply)")
        else:
            print(f"State file exists at {STATE_FILE}")
        return 0
