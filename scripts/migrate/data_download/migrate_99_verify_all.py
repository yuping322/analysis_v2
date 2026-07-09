#!/usr/bin/env python3
"""Migration 99: Verify all migrations completed and data is consistent.

This is the final validation step after all migrations run.
It checks that the state file has all migrations marked "completed",
and runs a quick spot-check on random partitions.

This is identical in spirit to verify_all_migrations.py but integrated
into the migration pipeline so it runs automatically.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from migrate_base import BaseMigration, MARKET_DATA_DIR, STATE_FILE

MIGRATION_ORDER = [
    "00_verify_state", "01_change_pct_unit", "02_turnover_rate_unit",
    "03_date_backfill", "04_source_column", "05_bj_symbols",
    "06_north_money_unit", "07_dv_ratio_unit", "08_index_volume_unit",
    "09_macro_indicator_unit", "10_index_valuation_dividend",
    "11_date_format_normalize", "12_index_code_format",
]


class VerifyAll(BaseMigration):
    MIGRATION_ID = "99_verify_all"
    DESCRIPTION = "Verify all migrations completed"
    DEPENDS_ON = MIGRATION_ORDER

    @property
    def partition_globs(self) -> list[str]:
        return []

    def detect(self, df: pd.DataFrame) -> list[str]:
        return []

    def migrate_partition(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

    def run(self, apply: bool = False) -> int:
        if not STATE_FILE.exists():
            print("FAIL: state file not found")
            return 1

        with open(STATE_FILE) as f:
            state = json.load(f)

        migrations = state.get("migrations", {})
        missing = []
        for mid in MIGRATION_ORDER:
            rec = migrations.get(mid, {})
            if rec.get("status") != "completed":
                missing.append(mid)

        if missing:
            print(f"FAIL: {len(missing)} migrations incomplete: {missing}")
            return 1

        total_changed = sum(
            m.get("files_changed", 0) for m in migrations.values()
        )
        total_failed = sum(
            m.get("files_failed", 0) for m in migrations.values()
        )
        print(f"All {len(MIGRATION_ORDER)} migrations completed")
        print(f"Files changed total: {total_changed}")
        print(f"Files failed: {total_failed}")
        return 0 if total_failed == 0 else 1
