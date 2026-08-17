"""Rebuild consolidated factor parquet from per-day factor files.

Re-runs ``analysis_v2.factor_batch.consolidation.merge.main`` over a list of
years, regenerating every
``data_cache/factors/consolidated_v3/<year>/factors_<YYYYMMDD>.parquet``
panel. Use after:

* factor_batch added new categories and you want a fresh ``consolidated_v3``
  snapshot
* a per-day factor file is corrected and the consolidated snapshot must be
  rebuilt
* a schema fix (e.g. drop all-NaN columns) lands in ``merge.py`` and old
  panels must be re-emitted

Usage:
    uv run python3 scripts/data/redo_consolidated.py
    uv run python3 scripts/data/redo_consolidated.py --years 2026
    uv run python3 scripts/data/redo_consolidated.py --years 2024 2025 2026

Output:
    Logs to logs/data/redo_consolidated_v3_<timestamp>.log
    Writes to data_cache/factors/consolidated_v3/<year>/factors_<YYYYMMDD>.parquet

Notes:
    * This script writes parquet files; do not abort mid-run.
    * While writing, downstream readers may see partial files; run during
      low-traffic windows.
    * On existing panels: merge.main overwrites the same path atomically.
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(str(Path(__file__).resolve().parents[2]))

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("redo_consolidated")


def _parse_args() -> tuple[list[str], str | None]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--years",
        nargs="+",
        default=["2024", "2025", "2026"],
        help="Years to rebuild (default: 2024 2025 2026)",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Override log path (default: logs/data/redo_consolidated_v3_<timestamp>.log)",
    )
    args = parser.parse_args()
    return args.years, args.log_file


def main() -> None:
    years, log_override = _parse_args()
    log_path = log_override or (
        f"logs/data/redo_consolidated_v3_{time.strftime('%Y%m%d_%H%M%S')}.log"
    )
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "a")

    from analysis_v2.factor_batch.consolidation.merge import main as run_merge

    log.write(f"=== START years={years} at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
    log.flush()

    rc_total = 0
    for y in years:
        log.write(f"=== {y} ===\n")
        log.flush()
        try:
            sys.argv = [
                "merge.py",
                "--factor-root",
                "data_cache/factors",
                "--output-dir",
                "data_cache/factors/consolidated_v3",
                "--start-date",
                f"{y}-01-01",
                "--end-date",
                f"{y}-12-31",
            ]
            run_merge()
        except SystemExit as e:
            log.write(f"  rc={e}\n")
            log.flush()
            rc_total += int(getattr(e, "code", 0) or 0)
        except Exception as e:
            log.write(f"  ERR: {type(e).__name__}: {e}\n")
            log.flush()
            rc_total += 1

    log.write(
        f"=== DONE at {time.strftime('%Y-%m-%d %H:%M:%S')} (rc_total={rc_total}) ===\n"
    )
    log.flush()
    log.close()
    sys.exit(rc_total)


if __name__ == "__main__":
    main()
