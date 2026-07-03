#!/usr/bin/env python3
"""
Fix #1: Remove embedded `date` column from parquet files where `date` 
is already the Hive partition column.

Affected tables:
  - industry_daily: first 436 partitions (2020-01-02 ~ 2021-10-22) have `date` as timestamp[ns]
  - index_daily_basic: ALL 2061 partitions have `date` as timestamp[ns]

These are safe to drop because `date` is already in the partition directory path.
"""

from __future__ import annotations

import os
import shutil
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

DATA_DIR = "data_cache/market_data"


def fix_industry_daily():
    """Drop `date` column from early industry_daily partitions."""
    base = os.path.join(DATA_DIR, "daily", "industry_daily")
    dirs = sorted(os.listdir(base))
    fixed = 0

    for subdir in dirs:
        spath = os.path.join(base, subdir)
        if not os.path.isdir(spath):
            continue
        files = [f for f in os.listdir(spath) if f.endswith(".parquet")]
        for fname in files:
            fpath = os.path.join(spath, fname)
            try:
                pf = pq.ParquetFile(fpath)
                col_names = [c.name for c in pf.schema_arrow]
                if "date" not in col_names:
                    continue  # Already clean
                # Read all columns except `date`
                tbl = pq.read_table(fpath)
                if "date" in tbl.column_names:
                    tbl = tbl.drop(["date"])
                    # Re-write
                    tmp = tempfile.NamedTemporaryFile(
                        dir=spath, prefix=".tmp_", suffix=".parquet", delete=False
                    )
                    try:
                        pq.write_table(tbl, tmp.name, flavor="spark")
                        os.replace(tmp.name, fpath)
                        fixed += 1
                    except Exception:
                        if os.path.exists(tmp.name):
                            os.unlink(tmp.name)
                        raise
            except Exception as e:
                print(f"  Error {fpath}: {e}")
    print(f"industry_daily: fixed {fixed} partitions")


def fix_index_daily_basic():
    """Drop `date` column from ALL index_daily_basic partitions."""
    base = os.path.join(DATA_DIR, "daily", "index_daily_basic")
    dirs = sorted(os.listdir(base))
    fixed = 0

    for subdir in dirs:
        spath = os.path.join(base, subdir)
        if not os.path.isdir(spath):
            continue
        files = [f for f in os.listdir(spath) if f.endswith(".parquet")]
        for fname in files:
            fpath = os.path.join(spath, fname)
            try:
                pf = pq.ParquetFile(fpath)
                col_names = [c.name for c in pf.schema_arrow]
                if "date" not in col_names:
                    continue
                tbl = pq.read_table(fpath)
                if "date" in tbl.column_names:
                    tbl = tbl.drop(["date"])
                    tmp = tempfile.NamedTemporaryFile(
                        dir=spath, prefix=".tmp_", suffix=".parquet", delete=False
                    )
                    try:
                        pq.write_table(tbl, tmp.name, flavor="spark")
                        os.replace(tmp.name, fpath)
                        fixed += 1
                    except Exception:
                        if os.path.exists(tmp.name):
                            os.unlink(tmp.name)
                        raise
            except Exception as e:
                print(f"  Error {fpath}: {e}")
    print(f"index_daily_basic: fixed {fixed} partitions")


def main():
    print("=== Fix #1: Remove embedded `date` columns ===\n")
    fix_industry_daily()
    fix_index_daily_basic()
    print("\nDone.")


if __name__ == "__main__":
    main()
