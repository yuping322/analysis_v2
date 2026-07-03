#!/usr/bin/env python3
"""
Fix #3: Fix achievement_xq schema inconsistency.

This table has two schema variants in the same partition:
  1. ['fund_code', '_source']
  2. ['performance_type', 'period', 'fund_return', 'fund_max_drawdown', 
     'period_rank', 'fund_code', '_source']

The first schema is a prior download that only got metadata (fund_code).
We need to re-download or merge.
"""

from __future__ import annotations

import os
import pyarrow as pa
import pyarrow.parquet as pq
import tempfile

DATA_DIR = "data_cache/market_data/meta/achievement_xq"


def fix():
    """Drop the partial schema variant (only fund_code)."""
    dirs = sorted(os.listdir(DATA_DIR))
    print(f"achievement_xq: {len(dirs)} partitions")
    
    removed_count = 0
    for subdir in dirs:
        spath = os.path.join(DATA_DIR, subdir)
        if not os.path.isdir(spath):
            continue
        files = [f for f in os.listdir(spath) if f.endswith(".parquet")]
        for fname in files:
            fpath = os.path.join(spath, fname)
            try:
                pf = pq.ParquetFile(fpath)
                cols = [c.name for c in pf.schema_arrow]
                # Remove if it's the partial schema (only fund_code + _source)
                if set(cols) == {"fund_code", "_source"}:
                    print(f"  Removing partial schema at {subdir}/{fname}")
                    os.remove(fpath)
                    removed_count += 1
            except Exception as e:
                print(f"  Error reading {fpath}: {e}")
    
    print(f"\nRemoved {removed_count} partial partitions")
    print("Run `analysis-v2 data sync daily` to re-download achievement data")


if __name__ == "__main__":
    fix()
