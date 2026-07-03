#!/usr/bin/env python3
"""
Fix old partitions in adj_factor and stock_valuation that are missing the `date` column.
Also fix daily_basic if needed (already done by fix_daily_basic_schema.py).

These partitions have the date encoded in the directory name (date=YYYY-MM-DD)
but don't have a `date` column in the parquet data. This script adds it back.

Affected:
  - adj_factor: 10 partitions (2013-01-04 ~ 2013-01-17)
  - stock_valuation: 612 partitions (2013-01-04 ~ 2015-07-14)
"""
import sys
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data_cache" / "market_data" / "daily"
TABLES = ["adj_factor", "stock_valuation"]


def fix_table(table: str):
    tdir = DATA_DIR / table
    if not tdir.exists():
        print(f"{table}: directory not found")
        return

    partitions = sorted([p for p in tdir.iterdir() if p.name.startswith("date=")])
    fixed = 0
    ok = 0
    for p in partitions:
        parquet_files = list(p.glob("*.parquet"))
        if not parquet_files:
            continue

        date_str = p.name.replace("date=", "")
        df = pd.read_parquet(parquet_files[0])

        if "date" in df.columns:
            ok += 1
            continue

        # Add date column
        df["date"] = pd.to_datetime(date_str)
        df.to_parquet(parquet_files[0], index=False)
        fixed += 1
        if fixed <= 5:
            print(f"  {p.name}: added date column")

    print(f"{table}: {fixed} fixed, {ok} already OK out of {len(partitions)} partitions")


if __name__ == "__main__":
    for table in TABLES:
        print(f"\n=== {table} ===")
        fix_table(table)
    print("\nDone!")
