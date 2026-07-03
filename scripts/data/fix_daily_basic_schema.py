#!/usr/bin/env python3
"""Fix daily_basic schema inconsistency: add missing `date` column and drop extra columns.

The canonical schema (from daily.py) expects these columns:
  symbol, date, pe_ttm, pe_lyr, pb, ps_ttm, pcf_ttm, dv_ratio, dv_ttm,
  total_mv, circ_mv, turnover_rate, turnover_rate_f, volume_ratio,
  total_share, float_share, free_share

Issues found:
  1. 540/828 partitions are MISSING the `date` column (read from partition name)
  2. Extra columns `close`, `pe`, `ps` exist in all partitions but are NOT in the schema
"""
import sys
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data_cache" / "market_data" / "daily"
TABLE = "daily_basic"
CANONICAL_COLS = [
    "symbol", "date", "pe_ttm", "pe_lyr", "pb", "ps_ttm", "pcf_ttm",
    "dv_ratio", "dv_ttm", "total_mv", "circ_mv", "turnover_rate",
    "turnover_rate_f", "volume_ratio", "total_share", "float_share", "free_share",
]
EXTRA_COLS = {"close", "pe", "ps"}  # not in canonical schema

def fix_partition(pdir: Path):
    """Fix a single partition: add date, drop extra cols, reorder."""
    parquet_files = list(pdir.glob("*.parquet"))
    if not parquet_files:
        return False, "no parquet files"

    date_str = pdir.name.replace("date=", "")
    df = pd.read_parquet(parquet_files[0])

    changes = []

    # 1. Add date column if missing
    if "date" not in df.columns:
        df["date"] = pd.to_datetime(date_str)
        changes.append("added date")

    # 2. Drop extra columns not in canonical schema
    to_drop = [c for c in df.columns if c not in CANONICAL_COLS and c not in ("_source",)]
    if to_drop:
        changes.append(f"dropped {to_drop}")
        df = df.drop(columns=to_drop)

    # 3. Reorder to match canonical schema (with extras appended)
    final_cols = [c for c in CANONICAL_COLS if c in df.columns]
    extra = [c for c in df.columns if c not in final_cols]
    df = df[final_cols + extra]

    # Write back
    df.to_parquet(parquet_files[0], index=False)
    return True, "; ".join(changes) if changes else "no change needed"


def main():
    tdir = DATA_DIR / TABLE
    partitions = sorted([p for p in tdir.iterdir() if p.name.startswith("date=")])

    fixed = 0
    unchanged = 0
    errors = 0

    for p in partitions:
        ok, msg = fix_partition(p)
        if "no change" in msg:
            unchanged += 1
        elif ok:
            fixed += 1
        else:
            errors += 1

        if msg != "no change needed":
            print(f"  {p.name}: {msg}")

    print(f"\nResults: {fixed} fixed, {unchanged} unchanged, {errors} errors of {len(partitions)} partitions")


if __name__ == "__main__":
    main()
