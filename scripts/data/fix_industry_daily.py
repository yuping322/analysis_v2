#!/usr/bin/env python3
"""
Fix industry_daily: consolidate per-industry parquet files into data.parquet
Uses ParquetFile API to bypass dataset schema merge issues.

Handles type inconsistencies across industry files:
  - industry_code: double | string | large_string  →  string
  - industry_name: large_string  →  string
  - date: date32[day]  →  timestamp[us]

Usage: python3 scripts/data/fix_industry_daily.py [--dry-run]
"""
from __future__ import annotations
import os, sys, shutil
from datetime import datetime
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent.parent
DDIR = ROOT / "data_cache" / "market_data" / "daily" / "industry_daily"
BDIR = ROOT / "data_cache" / "_backups_fix_ind_daily"
DRY = "--dry-run" in sys.argv
BDIR.mkdir(parents=True, exist_ok=True)

CANONICAL_COLS = {
    "date": pa.timestamp("us"),
    "industry_code": pa.utf8(),
    "industry_name": pa.utf8(),
    "open": pa.float64(),
    "high": pa.float64(),
    "low": pa.float64(),
    "close": pa.float64(),
    "volume": pa.float64(),
    "amount": pa.float64(),
    "change_pct": pa.float64(),
}

def log(m):
    print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)

def _normalize_table(tbl, ds_date, ind_name=None):
    """Normalize types and add missing columns, returning a canonical table."""
    cols = {}
    known_names = set()
    for ci, cn in enumerate(tbl.column_names):
        ct = tbl.column(ci).type
        arr = tbl.column(ci)
        target = CANONICAL_COLS.get(cn)
        if target is not None and ct != target:
            # Check if cast is safe
            if pa.types.is_date32(ct) and pa.types.is_timestamp(target):
                arr = arr.cast(target)
            elif pa.types.is_large_string(ct) and pa.types.is_string(target):
                arr = arr.cast(target)
            elif pa.types.is_floating(ct) and pa.types.is_string(target):
                # double → string for industry_code (values are all null anyway)
                arr = arr.cast(target)
            elif pa.types.is_integer(ct) and pa.types.is_float64(target):
                arr = arr.cast(target)
            elif pa.types.is_integer(ct) and pa.types.is_string(target):
                arr = arr.cast(target)
        cols[cn] = arr
        known_names.add(cn)
    # Add missing columns with nulls
    for cn, tp in CANONICAL_COLS.items():
        if cn not in known_names:
            cols[cn] = pa.array([None] * max(len(tbl), 1), type=tp)
    # Set industry_name if provided from filename
    if ind_name is not None and "industry_name" in cols:
        cols["industry_name"] = pa.array([ind_name] * max(len(tbl), 1), type=pa.utf8())
    # Set date if not present
    if "date" not in known_names:
        cols["date"] = pa.array([ds_date] * max(len(tbl), 1), type=pa.timestamp("us"))
    # Build in canonical order
    return pa.table({cn: cols[cn] for cn in CANONICAL_COLS})


# Find partitions without data.parquet
parts = sorted([p for p in DDIR.iterdir() if p.name.startswith('date=')])
to_fix = [p for p in parts if not (p / "data.parquet").exists()]
log(f"Found {len(to_fix)} partitions without data.parquet")

if not to_fix:
    log("Nothing to do!")
    sys.exit(0)

for pdir in to_fix:
    ds = pdir.name.replace('date=', '')
    ds_dt = datetime.strptime(ds, "%Y-%m-%d")
    industry_files = sorted([f for f in pdir.iterdir() if f.suffix == '.parquet'])
    if not industry_files:
        log(f"  {ds}: EMPTY dir, skipping")
        continue

    log(f"  {ds}: {len(industry_files)} industry files...")
    if DRY:
        continue

    # Backup
    bdir = BDIR / ds
    bdir.mkdir(parents=True, exist_ok=True)
    for f in industry_files:
        shutil.copy2(f, bdir / f.name)

    # Read and consolidate
    tbls = []
    for f in industry_files:
        try:
            # Extract industry name from filename (stem)
            ind_name = f.stem
            pf = pq.ParquetFile(f)
            for gi in range(pf.metadata.num_row_groups):
                t = pf.read_row_group(gi)
                if len(t) == 0:
                    continue
                t = _normalize_table(t, ds_dt, ind_name=ind_name)
                tbls.append(t)
        except Exception as e:
            log(f"    ERROR {f.name}: {e}")

    if tbls:
        combined = pa.concat_tables(tbls, promote_options="permissive")
        pq.write_table(combined, pdir / "data.parquet", version="2.6")
        # Remove per-industry files
        for f in industry_files:
            f.unlink()
        log(f"    -> data.parquet: {len(combined)} rows, {combined.num_columns} cols")
    else:
        log(f"    WARNING: no valid tables read, creating empty data.parquet")
        empty = pa.table({cn: pa.array([], type=tp) for cn, tp in CANONICAL_COLS.items()})
        pq.write_table(empty, pdir / "data.parquet", version="2.6")

log("Done!")
