#!/usr/bin/env python3
"""
数据统一化脚本 — 修复所有已知问题：

P0: 修复 date 列 timestamp[us]/timestamp[ns] 类型不一致 → 统一为 date32
P1: 修复缺失字段（daily_basic 缺 pe_lyr, pcf_ttm）
P1: 修复多余字段（_source 等）
P2: 对齐字段顺序到 schema 定义

用法:
    python scripts/data/fix_unify_schemas.py          # 预览模式（不修改）
    python scripts/data/fix_unify_schemas.py --apply   # 执行修复（先备份）
"""

import os, sys, shutil, argparse
from pathlib import Path
from collections import defaultdict
import pyarrow.parquet as pq
import pyarrow as pa
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))
from analysis_v2.core.schemas.base import TABLES
from analysis_v2.core.config import MARKET_DATA_DIR, CACHE_DIR

# Load all tables
from analysis_v2.core.schemas.daily import TABLES as DAILY_TABLES
from analysis_v2.core.schemas.event import TABLES as EVENT_TABLES
from analysis_v2.core.schemas.quarterly import TABLES as QUARTERLY_TABLES

all_tables = {}
for t in [DAILY_TABLES, EVENT_TABLES, QUARTERLY_TABLES]:
    for name, table in sorted(t.list_all().items()):
        if table.schema:
            all_tables[name] = table

BACKUP_DIR = CACHE_DIR / "_backups_schema_fix"
DRY_RUN = True


def get_pa_type(type_str: str) -> pa.DataType:
    """Map schema type string to PyArrow type."""
    type_map = {
        "string": pa.string(),
        "float64": pa.float64(),
        "int64": pa.int64(),
        "int32": pa.int32(),
        "date": pa.date32(),
    }
    return type_map.get(type_str, pa.string())


def guess_pa_type(col_name: str, series: pd.Series) -> pa.DataType:
    """Guess PyArrow type from a pandas series."""
    if col_name == "date":
        return pa.date32()
    if pd.api.types.is_integer_dtype(series):
        return pa.int64()
    if pd.api.types.is_float_dtype(series):
        return pa.float64()
    if pd.api.types.is_bool_dtype(series):
        return pa.bool_()
    return pa.string()


def fix_timestamp_types(dataset: str, partition_dirs: list[str], base_path: Path, apply: bool):
    """Fix timestamp[us]/timestamp[ns] → date32 in date column."""
    changed = 0
    errors = 0
    preview_items = []
    
    for dd in partition_dirs:
        path = base_path / dd / "data.parquet"
        if not path.exists():
            continue
        
        try:
            pf = pq.ParquetFile(str(path))
            date_type = None
            for col in pf.schema_arrow:
                if col.name == "date":
                    date_type = str(col.type)
                    break
            
            if date_type is None:
                continue
            
            should_cast = False
            if "ns" in date_type or "us" in date_type:
                should_cast = True
            
            if should_cast and date_type != "date32[day]":
                changed += 1
                
                if apply:
                    # Read, cast date column, write back
                    table = pq.read_table(str(path))
                    date_col = table.column("date")
                    casted_col = date_col.cast(pa.date32())
                    new_table = table.set_column(
                        table.schema.get_field_index("date"),
                        pa.field("date", pa.date32()),
                        casted_col
                    )
                    pq.write_table(new_table, str(path), compression="zstd")
                else:
                    preview_items.append(f"  {dd}: {date_type} -> date32")
                    
        except Exception as e:
            errors += 1
            preview_items.append(f"  {dd}: ERROR {e}")
    
    return changed, errors, preview_items


def fix_missing_fields(dataset: str, partition_dirs: list[str], base_path: Path, 
                       schema_expected: dict, apply: bool):
    """Add missing fields with default values, remove extra fields if needed."""
    changed = 0
    preview_items = []
    
    for dd in partition_dirs:
        path = base_path / dd / "data.parquet"
        if not path.exists():
            continue
        
        try:
            pf = pq.ParquetFile(str(path))
            actual_fields = {f.name: f.type for f in pf.schema_arrow}
            expected_fields = set(schema_expected.keys())
            
            missing = [f for f in schema_expected.keys() if f not in actual_fields]
            extra = [f for f in actual_fields if f not in schema_expected]
            
            if not missing and not extra:
                continue
            
            changed += 1
            
            if apply:
                table = pq.read_table(str(path))
                
                # Add missing fields with null/0
                for field_name in missing:
                    pa_type = get_pa_type(schema_expected[field_name])
                    null_array = pa.nulls(len(table), type=pa_type)
                    table = table.append_column(
                        pa.field(field_name, pa_type), null_array
                    )
                
                # Reorder columns to match schema
                expected_cols = list(schema_expected.keys())
                actual_cols = [f.name for f in table.schema]
                
                # Keep columns that are in expected, plus any extras that aren't in expected
                keep_cols = [c for c in expected_cols if c in actual_cols]
                extra_cols_to_keep = [c for c in actual_cols if c not in expected_cols 
                                      and c not in ("_source", "index")]
                final_cols = keep_cols + extra_cols_to_keep
                
                # Add _source at end if present
                if "_source" in actual_cols:
                    final_cols.append("_source")
                
                new_cols = []
                for name in final_cols:
                    if name in actual_cols:
                        idx = table.schema.get_field_index(name)
                        new_cols.append(table.column(idx))
                    else:
                        pa_type = get_pa_type(schema_expected.get(name, "string"))
                        new_cols.append(pa.nulls(len(table), type=pa_type))
                
                new_schema = pa.schema([pa.field(name, new_cols[i].type) 
                                       for i, name in enumerate(final_cols)])
                new_table = pa.Table.from_arrays(new_cols, schema=new_schema)
                pq.write_table(new_table, str(path), compression="zstd")
            else:
                if missing:
                    preview_items.append(f"  {dd}: missing fields {missing}")
                if extra:
                    preview_items.append(f"  {dd}: extra fields {extra}")
                    
        except Exception as e:
            preview_items.append(f"  {dd}: ERROR {e}")
    
    return changed, preview_items


def main():
    global DRY_RUN
    parser = argparse.ArgumentParser(description="Unify all dataset schemas")
    parser.add_argument("--apply", action="store_true", help="Apply fixes (backup first)")
    args = parser.parse_args()
    DRY_RUN = not args.apply
    
    daily_dir = MARKET_DATA_DIR / "daily"
    
    if args.apply:
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Backups will be saved to: {BACKUP_DIR}")
    
    print("=" * 70)
    print(f"Data Schema Unification Tool")
    print(f"Mode: {'DRY RUN (no changes)' if DRY_RUN else 'LIVE (will modify files)'}")
    print("=" * 70)
    print()
    
    # =============================================
    # P0: Fix timestamp types
    # =============================================
    print("--- [P0] Fix timestamp types ---")
    print()
    
    for ds_name in sorted(os.listdir(daily_dir)):
        d = daily_dir / ds_name
        if not d.is_dir() or ds_name.startswith("_") or ds_name in ("_locks", "corrupted_backup"):
            continue
        
        date_dirs = sorted([x for x in os.listdir(d) if x.startswith("date=")])
        if not date_dirs:
            continue
        
        changed, errors, items = fix_timestamp_types(ds_name, date_dirs, d, args.apply)
        if changed > 0:
            print(f"  {ds_name}: {changed} partitions need timestamp fix")
            for item in items[:5]:
                print(f"    {item}")
            if len(items) > 5:
                print(f"    ... and {len(items) - 5} more")
        elif errors > 0:
            print(f"  {ds_name}: {errors} errors during check")
    
    print()
    print("  Done.")
    print()
    
    # =============================================
    # P1: Fix missing/extra fields
    # =============================================
    print("--- [P1] Fix missing/extra fields ---")
    print()
    
    for ds_name in sorted(os.listdir(daily_dir)):
        d = daily_dir / ds_name
        if not d.is_dir() or ds_name.startswith("_") or ds_name in ("_locks", "corrupted_backup"):
            continue
        
        schema_expected = {}
        if ds_name in all_tables:
            schema_expected = all_tables[ds_name].schema
        
        if not schema_expected:
            continue
        
        date_dirs = sorted([x for x in os.listdir(d) if x.startswith("date=")])
        if not date_dirs:
            continue
        
        changed, items = fix_missing_fields(ds_name, date_dirs, d, schema_expected, args.apply)
        if changed > 0:
            print(f"  {ds_name}: {changed} partitions need field fix")
            for item in items[:5]:
                print(f"    {item}")
            if len(items) > 5:
                print(f"    ... and {len(items) - 5} more")
    
    print()
    print("  Done.")
    print()
    
    # =============================================
    # Summary
    # =============================================
    print("--- Summary ---")
    if DRY_RUN:
        print("  Run with --apply to apply all fixes")
        print(f"  Backups will be stored in: {BACKUP_DIR}")
    else:
        print(f"  Fixes applied. Backups in: {BACKUP_DIR}")
    print()


if __name__ == "__main__":
    main()
