#!/usr/bin/env python3
"""Fix structural data issues identified by audit.

Fixes:
  1. block_trade/date=2026-04-26/data.csv - leftover CSV file breaks Parquet reads
  2. share_structure - null type columns (empty dataset, corrupted schema)
  3. fund_ratings - empty dataset (0 rows, 0 cols)
  4. reits_spot - empty dataset (0 rows, 0 cols)
  5. industry (daily) - fetch_date has null type

Usage:
    python3 scripts/debug/fix_data_issues.py         # dry-run
    python3 scripts/debug/fix_data_issues.py --apply  # apply fixes
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from datetime import date, datetime

import pyarrow as pa
import pyarrow.parquet as pq

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

from analysis_v2.core.schemas import get_table_schema

MARKET_DATA = os.path.join(_PROJECT_ROOT, "data_cache", "market_data")
BACKUP_DIR = os.path.join(_PROJECT_ROOT, "data_cache", "data_fix_backup")
DRY_RUN = True


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    action = "[DRY-RUN]" if DRY_RUN else "[APPLY]"
    print(f"{action} {ts} {msg}")


def backup_path(abspath: str) -> str:
    rel = os.path.relpath(abspath, _PROJECT_ROOT)
    return os.path.join(BACKUP_DIR, rel.replace("/", "_"))


def fix_block_trade_csv() -> bool:
    """Remove leftover data.csv from block_trade/date=2026-04-26/"""
    part_dir = os.path.join(MARKET_DATA, "daily", "block_trade", "date=2026-04-26")
    csv_file = os.path.join(part_dir, "data.csv")
    if not os.path.isfile(csv_file):
        log("[OK]   block_trade CSV: already clean")
        return True

    if DRY_RUN:
        log("[FIX]  block_trade CSV: remove data.csv (leftover download artifact)")
        return True

    # Backup first
    bak = backup_path(csv_file)
    os.makedirs(BACKUP_DIR, exist_ok=True)
    shutil.copy2(csv_file, bak)
    log(f"[BACKUP] block_trade CSV: backed up to {bak}")

    os.remove(csv_file)

    # Verify
    if not os.path.isfile(csv_file):
        log(f"[FIXED] block_trade CSV: data.csv removed")
        return True
    else:
        log(f"[ERROR] block_trade CSV: failed to remove")
        return False


def _create_empty_dataset(
    name: str,
    table_dir: str,
    expected_schema: pa.Schema,
    storage_layer: str,
    partition_by: str | None = None,
) -> bool:
    """Recreate an empty/corrupted dataset with proper schema.

    If partition_by is set, creates a single partition with a dummy key.
    Otherwise creates a single file with the schema.
    """
    if not os.path.isdir(table_dir):
        os.makedirs(table_dir, exist_ok=True)

    has_null = False
    if partition_by:
        # For partitioned datasets, check if any partition exists
        partitions = sorted([d for d in os.listdir(table_dir) if d.startswith(f"{partition_by}=")])
        for p in partitions:
            fp = os.path.join(table_dir, p, "data.parquet")
            if os.path.isfile(fp):
                try:
                    s = pq.read_schema(fp)
                    for f in s:
                        if str(f.type) == "null":
                            has_null = True
                            break
                except Exception:
                    pass

    if not has_null:
        # Check if the dataset is fundamentally OK
        import pyarrow.dataset as ds
        try:
            d = ds.dataset(table_dir, format="parquet")
            if d.count_rows() == 0:
                pass  # Empty but valid - leave it
            else:
                # Has rows, check schema for null types
                for f in d.schema:
                    if str(f.type) == "null":
                        has_null = True
                        break
        except Exception:
            pass

    if not has_null:
        log(f"[OK]   {name}: already clean")
        return True

    if DRY_RUN:
        log(f"[FIX]  {name}: recreate with proper schema (null types detected)")
        return True

    # Backup the corrupted data
    bak = backup_path(table_dir)
    if os.listdir(table_dir):
        os.makedirs(BACKUP_DIR, exist_ok=True)
        tar_path = bak + ".tar"
        os.system(f"cd {os.path.dirname(table_dir)} && tar cf {tar_path} {os.path.basename(table_dir)}")
        log(f"[BACKUP] {name}: backed up to {tar_path}")

    # Remove corrupted partitions
    for item in os.listdir(table_dir):
        fp = os.path.join(table_dir, item)
        if os.path.isfile(fp):
            os.remove(fp)
        elif os.path.isdir(fp):
            shutil.rmtree(fp)

    # Write empty dataset with proper schema
    empty_table = pa.table({col: pa.array([], type=expected_schema.field(col).type) for col in expected_schema.names},
                           schema=expected_schema)

    if partition_by:
        # Write a single partition
        dummy_date = date(2026, 7, 1)
        part_name = f"{partition_by}={dummy_date.isoformat()}"
        part_dir = os.path.join(table_dir, part_name)
        os.makedirs(part_dir, exist_ok=True)
        fp = os.path.join(part_dir, "data.parquet")
        pq.write_table(empty_table, fp)
    else:
        fp = os.path.join(table_dir, "data.parquet")
        pq.write_table(empty_table, fp)

    # Verify
    try:
        import pyarrow.dataset as ds
        d = ds.dataset(table_dir, format="parquet")
        log(f"[FIXED] {name}: recreated with proper schema ({d.schema})")
        return True
    except Exception as e:
        log(f"[ERROR] {name}: verification failed: {e}")
        return False


def fix_share_structure() -> bool:
    """Fix share_structure - null types in empty dataset."""
    name = "share_structure"
    table_dir = os.path.join(MARKET_DATA, "event", name)
    ct = get_table_schema(name)
    if ct is None:
        log(f"[SKIP]  {name}: no schema definition found")
        return True

    pa_schema = pa.schema([
        pa.field(k, _type_mapping(v)) for k, v in ct.schema.items()
    ])
    return _create_empty_dataset(name, table_dir, pa_schema, ct.storage_layer, ct.partition_by)


def fix_fund_ratings() -> bool:
    """Fix fund_ratings - empty dataset with 0 columns. Recreate as empty partitioned."""
    name = "fund_ratings"
    table_dir = os.path.join(MARKET_DATA, "meta", name)
    ct = get_table_schema(name)

    if ct is not None:
        pa_schema = pa.schema([
            pa.field(k, _type_mapping(v)) for k, v in ct.schema.items()
        ])
        return _create_empty_dataset(name, table_dir, pa_schema, ct.storage_layer, ct.partition_by)

    # Not in schema - create minimal schema
    pa_schema = pa.schema([
        pa.field("fund_code", pa.string()),
        pa.field("rating_date", pa.date32()),
        pa.field("rating", pa.string()),
        pa.field("rating_agency", pa.string()),
    ])
    return _create_empty_dataset(name, table_dir, pa_schema, "meta")


def fix_reits_spot() -> bool:
    """Fix reits_spot - empty dataset with 0 columns."""
    name = "reits_spot"
    table_dir = os.path.join(MARKET_DATA, "meta", name)
    ct = get_table_schema(name)

    if ct is not None:
        pa_schema = pa.schema([
            pa.field(k, _type_mapping(v)) for k, v in ct.schema.items()
        ])
        return _create_empty_dataset(name, table_dir, pa_schema, ct.storage_layer, ct.partition_by)

    pa_schema = pa.schema([
        pa.field("symbol", pa.string()),
        pa.field("name", pa.string()),
        pa.field("close", pa.float64()),
        pa.field("change_pct", pa.float64()),
        pa.field("volume", pa.float64()),
        pa.field("amount", pa.float64()),
        pa.field("date", pa.date32()),
    ])
    return _create_empty_dataset(name, table_dir, pa_schema, "meta")


def fix_industry_daily_null_type() -> bool:
    """Fix industry (daily) - fetch_date has null type. This duplicates meta/industry data."""
    name = "industry (daily)"
    table_dir = os.path.join(MARKET_DATA, "daily", "industry")
    if not os.path.isdir(table_dir):
        log(f"[OK]   {name}: directory not found - already clean")
        return True

    # Check if there are non-standard files in the root
    root_files = [f for f in os.listdir(table_dir) if os.path.isfile(os.path.join(table_dir, f))]
    for rf in root_files:
        if DRY_RUN:
            log(f"[FIX]  {name}: non-standard file in root: {rf}")
        else:
            bak = backup_path(os.path.join(table_dir, rf))
            os.makedirs(BACKUP_DIR, exist_ok=True)
            shutil.copy2(os.path.join(table_dir, rf), bak)
            os.remove(os.path.join(table_dir, rf))
            log(f"[FIXED] {name}: removed {rf} (backed up)")

    # Check partitions for null types
    ct = get_table_schema("industry")
    if ct is None:
        log(f"[SKIP]  {name}: no schema definition")
        return True

    issues_fixed = 0
    partitions = sorted([d for d in os.listdir(table_dir) if d.startswith(f"{ct.partition_by}=")])
    for part in partitions:
        fp = os.path.join(table_dir, part, "data.parquet")
        if not os.path.isfile(fp):
            continue
        try:
            s = pq.read_schema(fp)
            has_null = any(str(f.type) == "null" for f in s)
            if has_null:
                if DRY_RUN:
                    log(f"[FIX]  {name}/{part}: has null types")
                    issues_fixed += 1
                else:
                    # Read and recast
                    pf = pq.ParquetFile(fp)
                    t = pf.read()
                    # Handle null columns
                    import pyarrow.dataset as ds
                    ct_schema = pa.schema([
                        pa.field(k, _type_mapping(v)) for k, v in ct.schema.items()
                    ])
                    # Build new table with proper types
                    cols = {}
                    for expected_field in ct_schema:
                        if expected_field.name in t.schema.names:
                            col_idx = t.schema.get_field_index(expected_field.name)
                            col = t.column(col_idx)
                            if str(col.type) == "null":
                                cols[expected_field.name] = pa.array([], type=expected_field.type)
                            else:
                                try:
                                    cols[expected_field.name] = col.cast(expected_field.type)
                                except Exception:
                                    cols[expected_field.name] = pa.array([None] * len(col), type=expected_field.type)
                        else:
                            cols[expected_field.name] = pa.array([None] * len(t), type=expected_field.type)

                    new_t = pa.table(cols, schema=ct_schema)
                    pq.write_table(new_t, fp)
                    log(f"[FIXED] {name}/{part}: recast to proper schema")
                    issues_fixed += 1
        except Exception as e:
            log(f"[ERROR] {name}/{part}: {e}")

    if issues_fixed == 0:
        log(f"[OK]   {name}: no issues found")

    return True


def _type_mapping(t: str) -> pa.DataType:
    """Map schema type strings to pyarrow types."""
    mapping = {
        "string": pa.string(),
        "date": pa.date32(),
        "float64": pa.float64(),
        "int64": pa.int64(),
        "bool": pa.bool_(),
        "timestamp[ns]": pa.timestamp("ns"),
        "timestamp[us]": pa.timestamp("us"),
        "timestamp[ms]": pa.timestamp("ms"),
    }
    return mapping.get(t, pa.string())


def main():
    global DRY_RUN
    parser = argparse.ArgumentParser(description="Fix data structural issues")
    parser.add_argument("--apply", action="store_true", help="Apply fixes (default: dry-run)")
    args = parser.parse_args()

    if args.apply:
        DRY_RUN = False
        print("RUNNING WITH --apply: fixes will be applied")
        print(f"Backups go to: {BACKUP_DIR}")
    else:
        print("DRY-RUN mode: no changes will be made. Use --apply to apply fixes.")
    print()

    fixes = [
        ("block_trade CSV", fix_block_trade_csv),
        ("share_structure (null types)", fix_share_structure),
        ("fund_ratings (empty)", fix_fund_ratings),
        ("reits_spot (empty)", fix_reits_spot),
        ("industry daily (null type)", fix_industry_daily_null_type),
    ]

    results = []
    for name, func in fixes:
        print(f"--- {name} ---")
        ok = func()
        results.append((name, ok))
        print()

    print("=" * 60)
    print("RESULTS:")
    for name, ok in results:
        status = "OK" if ok else "FAILED"
        print(f"  [{status:6s}] {name}")

    if DRY_RUN:
        print()
        print("No changes applied. Run with --apply to execute fixes.")


if __name__ == "__main__":
    main()
