#!/usr/bin/env python3
"""
批量合并因子 parquet — 2017-2026 全量合并，逐日期处理，错误容忍。

Usage:
    uv run python3 scripts/run_full_merge.py
"""

import subprocess
import time
from pathlib import Path

OUTPUT = "data_cache/factors/consolidated_v3"
FACTOR_ROOT = "data_cache/factors"

# 按年份范围分组合并，每组独立 subprocess 运行
GROUPS = [
    ("2017-01-01", "2019-12-31"),
    ("2020-01-01", "2022-12-31"),
    ("2023-01-01", "2025-12-31"),
    ("2026-01-01", "2026-12-31"),
]


def run_group(start: str, end: str, group_idx: int):
    log = f"logs/merge_group_{group_idx}_{start}_{end}.log"
    with open(log, "w") as f:
        r = subprocess.run(
            [
                "python3",
                "-u",
                "scripts/merge_factor_parquets.py",
                "--factor-root",
                FACTOR_ROOT,
                "--output-dir",
                OUTPUT,
                "--start-date",
                start,
                "--end-date",
                end,
            ],
            stdout=f,
            stderr=subprocess.STDOUT,
            timeout=3600,
        )
    return r.returncode, log


def main():
    Path(OUTPUT).mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    t0 = time.time()
    for i, (start, end) in enumerate(GROUPS):
        print(f"\n{'=' * 60}")
        print(f"Group {i + 1}/{len(GROUPS)}: {start} \u2192 {end}")
        print(f"{'=' * 60}")
        flush = True
        t1 = time.time()
        rc, log = run_group(start, end, i)
        elapsed = time.time() - t1

        nfiles = len(list(Path(OUTPUT).rglob("*.parquet")))
        print(f"  Return: {rc}, Files so far: {nfiles}, Time: {elapsed:.0f}s")

        if rc != 0:
            with open(log) as f:
                lines = f.readlines()
            print("  Last 5 lines of log:")
            for line in lines[-5:]:
                print(f"    {line.rstrip()}")
            print(f"  Group {i + 1} failed!")
        else:
            print(f"  Group {i + 1} done")

    print(f"\nTotal time: {time.time() - t0:.0f}s")
    ntotal = len(list(Path(OUTPUT).rglob("*.parquet")))
    print(f"Total consolidated files: {ntotal}")


if __name__ == "__main__":
    main()
