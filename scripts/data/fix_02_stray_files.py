#!/usr/bin/env python3
"""
Fix #2: Clean up stray/non-directory files, backup artifacts, and 
empty directories that aren't real data tables.

Actions:
  1. Remove .ROOT_BACKUP files in financial_income/balance/cashflow
  2. Clean up empty directories (that aren't meaningful)
  3. Handle non-dir files in table directories
"""

from __future__ import annotations

import os
import shutil

DATA_DIR = "data_cache/market_data"

# Files to remove (stray non-directory artifacts in table dirs)
STRAY_FILES = [
    "daily/corrupted_backup",        # Not a real table
    "daily/premium",                 # Empty/no data
    "daily/etf_hist_liquidity.parquet", # Standalone file
    "quarterly/financial_income/.data.parquet.ROOT_BACKUP",
    "quarterly/financial_balance/.data.parquet.ROOT_BACKUP",
    "quarterly/financial_cashflow/.data.parquet.ROOT_BACKUP",
]

# Empty directories to remove (no data)
EMPTY_DIRS = [
    "daily/_locks",
    "daily/industry",      # Empty (industry data is in meta/industry)
    "daily/limit_list",
]

# Meta directories with stray files to clean
META_STRAY = [
    "achievement_xq",  # Need to review - has two schemas
    "etf_fees",
    "etf_spot",
    "fund_rank",
    "lof_list",
]


def clean_stray_files():
    removed = 0
    for rel_path in STRAY_FILES:
        fpath = os.path.join(DATA_DIR, rel_path)
        if os.path.isfile(fpath):
            os.remove(fpath)
            print(f"  Removed: {rel_path}")
            removed += 1
        elif os.path.isdir(fpath):
            shutil.rmtree(fpath)
            print(f"  Removed dir: {rel_path}")
            removed += 1
        else:
            print(f"  Not found: {rel_path}")
    return removed


def clean_empty_dirs():
    removed = 0
    for rel_path in EMPTY_DIRS:
        dpath = os.path.join(DATA_DIR, rel_path)
        if os.path.isdir(dpath):
            contents = os.listdir(dpath)
            if not contents or all(
                f == ".DS_Store" for f in contents
            ):
                shutil.rmtree(dpath)
                print(f"  Removed empty dir: {rel_path}")
                removed += 1
            else:
                print(f"  Not empty: {rel_path} ({contents})")
        else:
            print(f"  Not found: {rel_path}")
    return removed


def clean_meta_stray():
    """Clean non-parquet files from meta directories."""
    cleaned = 0
    for tname in META_STRAY:
        dpath = os.path.join(DATA_DIR, "meta", tname)
        if not os.path.isdir(dpath):
            continue
        # If it has only non-parquet files, it's junk
        files = os.listdir(dpath)
        parquet_files = [f for f in files if f.endswith(".parquet")]
        if not parquet_files:
            shutil.rmtree(dpath)
            print(f"  Removed meta dir (no parquet): {tname}")
            cleaned += 1
        else:
            # Check all files inside
            for f in files:
                fpath = os.path.join(dpath, f)
                if os.path.isfile(fpath) and not f.endswith(".parquet") and not f.endswith(".DS_Store"):
                    os.remove(fpath)
                    print(f"  Removed stray file: meta/{tname}/{f}")
                    cleaned += 1
    return cleaned


def main():
    print("=== Fix #2: Clean up stray files, backups, empty dirs ===\n")
    
    n1 = clean_stray_files()
    n2 = clean_empty_dirs()
    n3 = clean_meta_stray()
    
    print(f"\nTotal: {n1} stray files, {n2} empty dirs, {n3} meta items cleaned")


if __name__ == "__main__":
    main()
