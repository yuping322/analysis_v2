#!/usr/bin/env python3
"""
Fast parallel data gap filler for analysis_v2.

Fills multiple tables concurrently in separate subprocesses.
Each table uses a different Tushare API, so they can run in parallel
without conflicting rate limits.

Usage:
  # Preview
  python3 scripts/data/fast_fill_all.py --preview

  # Fill all tables (concurrent subprocesses)
  python3 scripts/data/fast_fill_all.py --all

  # Fill specific table
  python3 scripts/data/fast_fill_all.py --table adj_factor

  # Fill with concurrency (default: 2 tables at a time)
  python3 scripts/data/fast_fill_all.py --all --jobs 2
"""

import argparse
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
FILL_SCRIPT = PROJECT_ROOT / "scripts" / "data" / "fill_critical_gaps_parallel.py"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("fast_fill")


def get_existing_dates(table: str) -> set[str]:
    tdir = DATA_DIR / table
    if not tdir.exists():
        return set()
    return {
        p.name.replace("date=", "")
        for p in tdir.iterdir()
        if p.name.startswith("date=") and p.is_dir()
    }


def get_local_trading_days() -> set[str]:
    tdir = DATA_DIR / "stock_daily"
    if not tdir.exists():
        return set()
    return {
        p.name.replace("date=", "")
        for p in tdir.iterdir()
        if p.name.startswith("date=") and p.is_dir()
    }


def preview_gaps():
    stock_days = get_local_trading_days()
    if not stock_days:
        logger.warning("No stock_daily data found!")
        return None

    tables = [
        ("stock_valuation", 2013, "⭐ Critical"),
        ("adj_factor", 2013, "⭐ Critical"),
        ("daily_basic", 2018, "⭐ Critical"),
        ("money_flow", 2020, "🔷 Important"),
        ("margin_trading", 2020, "🔷 Important"),
    ]

    print(f"\n{'Table':<20} {'Have':>6} {'Missing':>8} {'Range':<30} {'Priority'}")
    print("-" * 80)

    total_missing = 0
    for table, start_year, priority in tables:
        existing = get_existing_dates(table)
        expected = {d for d in stock_days if d >= f"{start_year}-01-01"}
        missing = sorted(expected - existing)
        have = len(existing)

        if existing:
            sorted_ex = sorted(existing)
            rng = f"{sorted_ex[0]} ~ {sorted_ex[-1]}"
        else:
            rng = "NO DATA"

        warn = " ⚠" if len(missing) > 100 else ""
        print(f"{table:<20} {have:>6} {len(missing):>8}{warn}  {rng:<30} {priority}")
        total_missing += len(missing)

    print("-" * 80)
    print(f"{'TOTAL':<20} {'':>6} {total_missing:>8}")
    print()

    if total_missing > 0:
        est_min = total_missing // 20  # rough estimate with concurrent fills
        print(f"Estimated time with concurrent fills: ~{est_min} min")

    return total_missing


def run_table_fill(table: str, log_dir: Path) -> subprocess.Popen:
    """Run fill for a single table in a subprocess."""
    log_file = log_dir / f"{table}.log"
    logger.info("  Starting %s → %s", table, log_file.name)

    cmd = [
        sys.executable,
        str(FILL_SCRIPT),
        "--table",
        table,
        "--workers",
        "2",
    ]

    f = open(log_file, "w")
    return subprocess.Popen(
        cmd,
        stdout=f,
        stderr=subprocess.STDOUT,
        cwd=str(PROJECT_ROOT),
    )


def main():
    parser = argparse.ArgumentParser(description="Fast parallel data gap filler")
    parser.add_argument("--preview", action="store_true", help="Preview gaps")
    parser.add_argument("--table", type=str, help="Fill a specific table")
    parser.add_argument(
        "--all", action="store_true", help="Fill all tables concurrently"
    )
    parser.add_argument("--jobs", type=int, default=2, help="Max concurrent fills")
    args = parser.parse_args()

    if args.preview or not (args.table or args.all):
        preview_gaps()
        return

    if args.table:
        # Single table — run directly
        logger.info("Filling single table: %s", args.table)
        cmd = [
            sys.executable,
            str(FILL_SCRIPT),
            "--table",
            args.table,
            "--workers",
            "2",
        ]
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        sys.exit(proc.returncode)

    if args.all:
        tables = ["adj_factor", "daily_basic", "money_flow", "margin_trading"]
        stock_days = get_local_trading_days()

        # Check what needs filling
        to_fill = []
        for table in tables:
            existing = get_existing_dates(table)
            start = {
                "adj_factor": 2013,
                "daily_basic": 2018,
                "money_flow": 2020,
                "margin_trading": 2014,
            }
            expected = {d for d in stock_days if d >= f"{start.get(table, 2013)}-01-01"}
            missing = sorted(expected - existing)
            if missing:
                to_fill.append((table, len(missing)))
                logger.info(
                    "  %s: %d dates to fill (%s ~ %s)",
                    table,
                    len(missing),
                    missing[0],
                    missing[-1],
                )

        if not to_fill:
            logger.info("All tables complete!")
            return

        log_dir = (
            PROJECT_ROOT / "logs" / f"fill_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        log_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Starting %d tables concurrently (max %d jobs)", len(to_fill), args.jobs
        )
        logger.info("Logs: %s", log_dir)

        # Run fills with job control
        running: dict[str, tuple[subprocess.Popen, float]] = {}
        completed = {}
        queue = [t for t, _ in to_fill]

        while queue or running:
            # Start new jobs if slots available
            while len(running) < args.jobs and queue:
                table = queue.pop(0)
                proc = run_table_fill(table, log_dir)
                running[table] = (proc, time.time())

            # Check running processes
            for table in list(running.keys()):
                proc, start_time = running[table]
                ret = proc.poll()
                if ret is not None:
                    elapsed = time.time() - start_time
                    elapsed_str = (
                        f"{elapsed / 60:.0f}m" if elapsed > 60 else f"{elapsed:.0f}s"
                    )
                    status = "✓" if ret == 0 else "✗"
                    logger.info(
                        "  %s %s (%s, exit=%d)", status, table, elapsed_str, ret
                    )
                    completed[table] = ret
                    del running[table]
                    # Show final line from log
                    log_file = log_dir / f"{table}.log"
                    if log_file.exists():
                        with open(log_file) as f:
                            lines = f.readlines()
                            for line in lines[-3:]:
                                if (
                                    "done" in line.lower()
                                    or "error" in line.lower()
                                    or "100%" in line
                                ):
                                    logger.info("    %s", line.strip())

            if running:
                time.sleep(5)

        # Summary
        print()
        print("=" * 60)
        print("FILL SUMMARY")
        print("=" * 60)
        total_rows = 0
        for table, _ in to_fill:
            existing = get_existing_dates(table)
            status = "✓" if completed.get(table, -1) == 0 else "✗"
            logger.info("  %s %s: %d partitions", status, table, len(existing))


if __name__ == "__main__":
    main()
