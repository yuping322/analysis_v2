#!/usr/bin/env python3
"""Run all migrations in order. Dry-run by default.

Usage:
    uv run python scripts/migrate/data_download/run_all_migrations.py
    uv run python scripts/migrate/data_download/run_all_migrations.py --apply
    uv run python scripts/migrate/data_download/run_all_migrations.py --from 03
    uv run python scripts/migrate/data_download/run_all_migrations.py --from 03 --apply
    uv run python scripts/migrate/data_download/run_all_migrations.py --only 03
    uv run python scripts/migrate/data_download/run_all_migrations.py --only 03 --apply
    uv run python scripts/migrate/data_download/run_all_migrations.py --rollback --to 02
    uv run python scripts/migrate/data_download/run_all_migrations.py --rollback 01_change_pct_unit  --apply
"""

from __future__ import annotations

import argparse
import importlib
import logging
import pkgutil
import sys
import time
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("run_all_migrations")

# the canonical order — mirrors BaseMigration.MIGRATION_ORDER
MIGRATION_ORDER: list[str] = [
    "00_verify_state",
    "01_change_pct_unit",
    "02_turnover_rate_unit",
    "03_date_backfill",
    "04_source_column",
    "05_bj_symbols",
    "06_north_money_unit",
    "07_dv_ratio_unit",
    "08_index_volume_unit",
    "09_macro_indicator_unit",
    "10_index_valuation_dividend",
    "11_date_format_normalize",
    "12_index_code_format",
    "99_verify_all",
]


def _discover_migrations() -> dict[str, Any]:
    """Auto-discover all migrate_*.py modules and instantiate their migration class."""
    pkg_dir = Path(__file__).parent
    spec = pkgutil.iter_modules([str(pkg_dir)])
    migrations: dict[str, Any] = {}

    sys.path.insert(0, str(pkg_dir.parent.parent))  # for relative imports in scripts

    for mod_info in spec:
        mod_name = mod_info.name
        if not mod_name.startswith("migrate_"):
            continue

        try:
            module = importlib.import_module(
                f"scripts.migrate.data_download.{mod_name}"
            )
        except ImportError:
            try:
                module = importlib.import_module(mod_name)
            except ImportError:
                logger.warning("cannot import %s, skipping", mod_name)
                continue

        # find the subclass of BaseMigration
        for attr_name in dir(module):
            cls = getattr(module, attr_name)
            if isinstance(cls, type) and hasattr(cls, "MIGRATION_ID"):
                if cls.__module__ != "migrate_base":
                    mid = cls.MIGRATION_ID
                    try:
                        migrations[mid] = cls()
                    except Exception as e:
                        logger.warning("cannot instantiate %s: %s", attr_name, e)

    return migrations


def main() -> None:
    parser = argparse.ArgumentParser(description="Run migrations in dependency order")
    parser.add_argument("--apply", action="store_true", help="Actually write changes")
    parser.add_argument(
        "--from",
        dest="from_step",
        type=str,
        help="Start from this step (MIGRATION_ID or partial match)",
    )
    parser.add_argument(
        "--only", type=str, help="Run only this step (MIGRATION_ID or partial match)"
    )
    parser.add_argument(
        "--rollback",
        nargs="?",
        const="__list__",
        help="Rollback (optionally specify MIGRATION_ID)",
    )
    parser.add_argument("--to", type=str, help="Rollback to this step (inclusive)")
    parser.add_argument(
        "--list",
        action="store_true",
        dest="list_steps",
        help="List all migrations and exit",
    )
    args = parser.parse_args()

    migrations = _discover_migrations()

    if args.list_steps:
        print(f"{'Step':25s} {'Status':12s} {'Description'}")
        print("-" * 80)
        for mid in MIGRATION_ORDER:
            inst = migrations.get(mid)
            desc = inst.DESCRIPTION if inst else "(not implemented yet)"
            status = _get_status(mid)
            print(f"{mid:25s} {status:12s} {desc}")
        return

    # ── rollback mode ──
    if args.rollback is not None:
        _handle_rollback(migrations, args)
        return

    # ── filter steps ──
    if args.only:
        candidates = _match_step(args.only, migrations)
        if len(candidates) != 1:
            logger.error(
                "--only matched %d steps (need 1): %s", len(candidates), candidates
            )
            sys.exit(2)
        run_list = [candidates[0]]
    elif args.from_step:
        start_idx = _find_start_index(args.from_step)
        run_list = MIGRATION_ORDER[start_idx:]
    else:
        run_list = list(MIGRATION_ORDER)

    # filter out already-completed
    to_run = []
    for mid in run_list:
        rec = _get_record(mid)
        if rec and rec.get("status") == "completed":
            logger.info("SKIP %s  (already completed)", mid)
            continue
        inst = migrations.get(mid)
        if inst is None:
            logger.warning("SKIP %s  (not implemented)", mid)
            continue
        to_run.append((mid, inst))

    if not to_run:
        logger.info("Nothing to run — all migrations completed or not implemented.")
        return

    logger.info("Will run %d migrations in order:", len(to_run))
    for mid, _ in to_run:
        logger.info("  %s", mid)

    if not args.apply:
        logger.info("── DRY-RUN MODE (pass --apply to write) ──")

    t0 = time.time()
    exit_code = 0
    for mid, inst in to_run:
        logger.info("")
        logger.info(">>> Running migration: %s", mid)
        code = inst.run(apply=args.apply)
        if code != 0:
            logger.error("Migration %s failed (exit=%d)", mid, code)
            exit_code = 1
            break
    elapsed = time.time() - t0
    logger.info("")
    logger.info("All migrations completed in %.1fs (exit=%d)", elapsed, exit_code)
    sys.exit(exit_code)


def _handle_rollback(migrations: dict, args: argparse.Namespace) -> None:
    if args.rollback == "__list__":
        # list available backups
        backup_root = Path("data_cache/.migrate_backup")
        if backup_root.exists():
            dirs = sorted(backup_root.iterdir())
            logger.info("Available backups (%d):", len(dirs))
            for d in dirs[-20:]:
                logger.info("  %s", d.name)
        else:
            logger.info("No backup directory found")
        return

    # rollback specific migration or --to
    target = args.rollback  # specific MIGRATION_ID
    to_step = args.to

    # determine which migrations to rollback
    if target:
        rollback_list = [target]
    elif to_step:
        start_idx = _find_start_index(to_step)
        rollback_list = MIGRATION_ORDER[start_idx:]
    else:
        logger.error("Specify migration to rollback or --to <step>")
        sys.exit(2)

    for mid in rollback_list:
        inst = migrations.get(mid)
        if inst is None:
            logger.warning("No implementation for %s, skipping rollback", mid)
            continue
        if args.apply:
            logger.info("Rolling back %s ...", mid)
            inst.rollback()
        else:
            logger.info("WOULD rollback %s (pass --apply)", mid)


def _find_start_index(from_step: str) -> int:
    """Find index in MIGRATION_ORDER for a step identifier (num or partial name)."""
    candidates = _match_step(from_step, dict.fromkeys(MIGRATION_ORDER))
    if len(candidates) == 0:
        logger.error("No migration matches '%s'", from_step)
        sys.exit(2)
    if len(candidates) > 1:
        logger.error("Ambiguous: '%s' matches %s", from_step, candidates)
        sys.exit(2)
    return MIGRATION_ORDER.index(candidates[0])


def _match_step(pattern: str, migrations: dict[str, Any]) -> list[str]:
    """Match a step by MIGRATION_ID, number prefix, or partial name."""
    pattern_lower = pattern.lower().lstrip("0")
    candidates = []
    for mid in MIGRATION_ORDER:
        if mid == pattern or mid.lstrip("0") == pattern_lower:
            return [mid]
        if mid.startswith(pattern):
            candidates.append(mid)
        elif pattern in mid:
            candidates.append(mid)
        elif mid.split("_", 1)[0].lstrip("0") == pattern_lower:
            candidates.append(mid)
    return candidates


def _get_record(mid: str) -> dict | None:
    state_file = Path("data_cache/.migration_state.json")
    if not state_file.exists():
        return None
    import json

    try:
        with open(state_file) as f:
            state = json.load(f)
        return state.get("migrations", {}).get(mid)
    except Exception:
        return None


def _get_status(mid: str) -> str:
    rec = _get_record(mid)
    if rec is None:
        return "not started"
    return rec.get("status", "unknown")


if __name__ == "__main__":
    main()
