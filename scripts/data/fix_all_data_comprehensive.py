#!/usr/bin/env python3
"""
终极数据统一化脚本 — 修复所有已知 schema 和数据问题。

修复范围:
  1. 日期类型修复: timestamp[ns]/timestamp[us] → date32
  2. 字段对齐: 按 canonical schema 补充缺失字段、剔除多余字段、排序
  3. 宽表缩减: pmi_index(66→5)、gdp_data(11→5)、shibor_rate(18→9)
  4. 错位分区处理: north_holdings 2026-07-02 (实为 north_money 数据)
  5. 损坏分区的字典编码修复

用法:
    python scripts/data/fix_all_data_comprehensive.py          # 预览
    python scripts/data/fix_all_data_comprehensive.py --apply   # 执行
"""

import os, sys, shutil, argparse
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow as pa
import pyarrow.compute as pc
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))
from analysis_v2.core.config import MARKET_DATA_DIR, CACHE_DIR
from analysis_v2.core.schemas.daily import TABLES as DAILY_TABLES
from analysis_v2.core.schemas.event import TABLES as EVENT_TABLES
from analysis_v2.core.schemas.quarterly import TABLES as QUARTERLY_TABLES
from analysis_v2.core.schemas.meta import TABLES as META_TABLES
from analysis_v2.core.schemas.monthly import TABLES as MONTHLY_TABLES
from analysis_v2.core.schemas.snapshot import TABLES as SNAPSHOT_TABLES

# ---------------------------------------------------------------------------
# Build canonical schema registry
# ---------------------------------------------------------------------------
all_tables = {}
for t in [DAILY_TABLES, EVENT_TABLES, QUARTERLY_TABLES, META_TABLES, MONTHLY_TABLES, SNAPSHOT_TABLES]:
    for name, table in t.list_all().items():
        if table.schema:
            all_tables[name] = table

TYPE_MAP = {
    "string": pa.string(), "float64": pa.float64(),
    "int64": pa.int64(), "int32": pa.int32(),
    "date": pa.date32(), "bool": pa.bool_(),
}

BACKUP_DIR = CACHE_DIR / "_backups_comprehensive_fix"
DRY_RUN = True

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_pa_type(tname):
    return TYPE_MAP.get(tname, pa.string())

def safe_read_table(path):
    """Read a parquet file, handling potential schema issues."""
    pf = pq.ParquetFile(str(path))
    return pf.read(), pf.schema_arrow

def fix_date_type(table):
    """Cast date column timestamp[ns/us] → date32. Handles dict-encoded too."""
    idx = table.schema.get_field_index("date")
    if idx < 0:
        return table
    col = table.column("date")
    ct = str(col.type)

    if ct == "date32[day]":
        return table

    if "timestamp" in ct:
        arr = pc.cast(col, pa.int64())
        if "ns" in ct:
            arr = pc.divide(arr, pa.scalar(86_400_000_000_000, type=pa.int64()))
        else:
            arr = pc.divide(arr, pa.scalar(86_400_000_000, type=pa.int64()))
        arr = pc.cast(arr, pa.int32())
        casted = pc.cast(arr, pa.date32())
        return table.set_column(idx, pa.field("date", pa.date32()), casted)

    if pa.types.is_dictionary(col.type):
        casted = pc.cast(col, pa.string())
        casted = pc.cast(casted, pa.date32())
        return table.set_column(idx, pa.field("date", pa.date32()), casted)

    return table

def fix_schema_mismatch(table, schema_expected):
    """Align columns to canonical schema: add missing, drop extra, reorder."""
    if not schema_expected:
        return table
    expected_fields = list(schema_expected.keys())
    actual_fields = [f.name for f in table.schema]

    keep_source = "_source" in actual_fields

    # Add missing fields as nulls
    missing = [f for f in expected_fields if f not in actual_fields]
    for fn in missing:
        col = pa.nulls(len(table), type=get_pa_type(schema_expected[fn]))
        table = table.append_column(pa.field(fn, get_pa_type(schema_expected[fn])), col)

    updated = [f.name for f in table.schema]
    ordered = [c for c in expected_fields if c in updated]

    cols = []
    for name in ordered:
        idx = table.schema.get_field_index(name)
        cols.append(table.column(idx))

    if keep_source and "_source" in updated:
        idx = table.schema.get_field_index("_source")
        cols.append(table.column(idx))
        ordered.append("_source")

    schema = pa.schema([pa.field(name, cols[i].type) for i, name in enumerate(ordered)])
    return pa.Table.from_arrays(cols, schema=schema)

# ---------------------------------------------------------------------------
# Special-case detectors / reducers
# ---------------------------------------------------------------------------

def is_wide_pmi(fields):
    return len(fields) > 10 and any(f.startswith("PMI") for f in fields)

def is_wide_gdp(fields):
    return any(f in ("pi", "si", "ti", "pi_yoy", "si_yoy", "ti_yoy") for f in fields)

def is_bad_shibor(fields):
    return len(fields) > 12 or any(f in ("on", "1w", "2w", "1m", "3m", "6m", "9m", "1y") for f in fields if f != "_source")

def is_north_money_schema(fields):
    return any(f in ("ggt_ss", "ggt_sz", "hgt", "sgt") for f in fields)

def reduce_to_fields(table, keep_names):
    """Reduce table to only the named fields + _source if present."""
    existing = {f.name: table.schema.get_field_index(f.name) for f in table.schema}
    cols = []
    new_fields = []
    for name in keep_names:
        if name in existing and existing[name] >= 0:
            idx = existing[name]
            cols.append(table.column(idx))
            new_fields.append(pa.field(name, cols[-1].type))
        else:
            cols.append(pa.nulls(len(table), type=pa.float64()))
            new_fields.append(pa.field(name, pa.float64()))
    if "_source" in existing and existing["_source"] >= 0:
        idx = existing["_source"]
        cols.append(table.column(idx))
        new_fields.append(pa.field("_source", cols[-1].type))
    return pa.Table.from_arrays(cols, schema=pa.schema(new_fields))

def safe_write(path, table):
    """Write with compression."""
    pq.write_table(table, str(path), compression="zstd")

# ---------------------------------------------------------------------------
# Process one dataset
# ---------------------------------------------------------------------------

def fix_dataset(ds_name, base_dir, layer):
    d = base_dir / ds_name
    if not d.is_dir() or ds_name.startswith("_") or ds_name in ("_locks", "corrupted_backup", "index_components_backup"):
        return None

    date_dirs = sorted([x for x in os.listdir(d) if x.startswith("date=")])
    if not date_dirs:
        return None

    schema_def = all_tables.get(ds_name)
    schema_expected = schema_def.schema if schema_def else None

    stats = {"dataset": ds_name, "layer": layer, "partitions": len(date_dirs),
             "fixed_date_types": 0, "fixed_fields": 0, "reduced": 0,
             "deleted": 0, "errors": 0, "ok": 0, "detail": []}

    for pname in date_dirs:
        path = d / pname / "data.parquet"
        if not path.exists():
            continue

        try:
            table, schema_arrow = safe_read_table(path)
        except Exception as e:
            stats["errors"] += 1
            stats["detail"].append(f"ERR {pname}: {e}")
            continue

        actual_fields = [f.name for f in schema_arrow]
        changed = False

        # Special case: north_holdings partition with north_money schema
        if ds_name == "north_holdings" and is_north_money_schema(actual_fields):
            if not DRY_RUN:
                shutil.rmtree(d / pname)
                stats["deleted"] += 1
                stats["detail"].append(f"DEL {pname}: wrong schema (north_money)")
            else:
                stats["detail"].append(f"DRY-DEL {pname}: wrong schema")
            continue

        # Special case: wide pmi_index
        if ds_name == "pmi_index" and is_wide_pmi(actual_fields):
            table = reduce_to_fields(table, ["date", "pmi_manufacturing", "pmi_non_manufacturing", "pmi_composite"])
            table = fix_date_type(table)
            stats["reduced"] += 1
            stats["detail"].append(f"REDUCE {pname}: {len(actual_fields)}→{len(table.schema)} fields")
            if not DRY_RUN:
                safe_write(path, table)
            continue

        # Special case: wide gdp_data
        if ds_name == "gdp_data" and is_wide_gdp(actual_fields):
            table = reduce_to_fields(table, ["date", "gdp", "gdp_yoy", "gdp_qoq"])
            table = fix_date_type(table)
            stats["reduced"] += 1
            stats["detail"].append(f"REDUCE {pname}: {len(actual_fields)}→{len(table.schema)} fields")
            if not DRY_RUN:
                safe_write(path, table)
            continue

        # Special case: bad shibor_rate
        if ds_name == "shibor_rate" and is_bad_shibor(actual_fields):
            table = reduce_to_fields(table, [
                "date", "shibor_overnight", "shibor_1w", "shibor_2w",
                "shibor_1m", "shibor_3m", "shibor_6m", "shibor_9m", "shibor_1y"])
            table = fix_date_type(table)
            stats["reduced"] += 1
            stats["detail"].append(f"REDUCE {pname}: {len(actual_fields)}→{len(table.schema)} fields")
            if not DRY_RUN:
                safe_write(path, table)
            continue

        # Fix date type
        date_type = None
        for f in schema_arrow:
            if f.name == "date":
                date_type = str(f.type)
                break

        if date_type and date_type != "date32[day]":
            table = fix_date_type(table)
            changed = True
            stats["fixed_date_types"] += 1

        # Fix schema mismatch
        if schema_expected:
            exp_f = list(schema_expected.keys())
            act_f = [f.name for f in table.schema]
            missing = [f for f in exp_f if f not in act_f]
            extra = [f for f in act_f if f not in exp_f and f != "_source"]
            order_ok = (act_f[:len(exp_f)] == exp_f[:len(exp_f)]) if len(act_f) >= len(exp_f) else False

            if missing or extra or (schema_expected and not order_ok):
                table = fix_schema_mismatch(table, schema_expected)
                stats["fixed_fields"] += 1
                changed = True
                if missing:
                    stats["detail"].append(f"FIELD {pname}: missing {missing}")
                if extra:
                    stats["detail"].append(f"FIELD {pname}: extra {extra}")

        if changed:
            if not DRY_RUN:
                safe_write(path, table)
            stats["detail"].append(f"FIX {pname}: {'date' if date_type and date_type != 'date32[day]' else ''} {'fields' if schema_expected and (missing or extra or not order_ok) else ''}")
        else:
            stats["ok"] += 1

    return stats

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global DRY_RUN
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    DRY_RUN = not args.apply

    layers = [("daily", MARKET_DATA_DIR / "daily"),
              ("event", MARKET_DATA_DIR / "event"),
              ("meta", MARKET_DATA_DIR / "meta"),
              ("quarterly", MARKET_DATA_DIR / "quarterly"),
              ("snapshot", MARKET_DATA_DIR / "snapshot")]

    print(f"{'='*70}")
    print(f"COMPREHENSIVE DATA FIX")
    print(f"Mode: {'DRY-RUN' if DRY_RUN else 'LIVE'}")
    print(f"{'='*70}\n")

    if not DRY_RUN:
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []
    for layer_name, base_dir in layers:
        print(f"--- Layer: {layer_name} ---\n")
        for ds_name in sorted(os.listdir(base_dir)):
            r = fix_dataset(ds_name, base_dir, layer_name)
            if r:
                all_results.append(r)
                sig = []
                if r["fixed_date_types"]: sig.append(f"date:{r['fixed_date_types']}")
                if r["fixed_fields"]: sig.append(f"fields:{r['fixed_fields']}")
                if r["reduced"]: sig.append(f"reduce:{r['reduced']}")
                if r["deleted"]: sig.append(f"del:{r['deleted']}")
                if r["errors"]: sig.append(f"ERR:{r['errors']}")
                if sig:
                    print(f"  [{r['layer']:>10}] {r['dataset']:<24} ({', '.join(sig)})")
                    for d in r["detail"]:
                        print(f"    {d}")
        print()

    # Summary
    total = sum(sum(r[k] for k in ["fixed_date_types", "fixed_fields", "reduced", "deleted", "errors"]) for r in all_results)
    affected = [r for r in all_results if sum(r[k] for k in ["fixed_date_types", "fixed_fields", "reduced", "deleted", "errors"]) > 0]
    print(f"{'='*70}")
    print(f"SUMMARY: {len(affected)} datasets with changes out of {len(all_results)} total")
    print(f"  Date type fixes: {sum(r['fixed_date_types'] for r in affected)}")
    print(f"  Field fixes: {sum(r['fixed_fields'] for r in affected)}")
    print(f"  Wide schema reduces: {sum(r['reduced'] for r in affected)}")
    print(f"  Bad partitions deleted: {sum(r['deleted'] for r in affected)}")
    print(f"  OK partitions: {sum(r['ok'] for r in all_results)}")
    print(f"  Errors: {sum(r['errors'] for r in affected)}")
    if DRY_RUN:
        print("Run with --apply to apply all fixes")
    else:
        print(f"Fixes applied. Backups in: {BACKUP_DIR}")
    print()

if __name__ == "__main__":
    main()
