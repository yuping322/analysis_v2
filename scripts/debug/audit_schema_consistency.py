#!/usr/bin/env python3
"""
Comprehensive schema audit: compares actual parquet data schemas 
against canonical schema definitions from core/schemas/.

Detects:
- Field name mismatches (e.g., schema says "pe_ratio" but data has "pe")
- Type mismatches (e.g., schema says "float64" but data has "double")
- Extra or missing fields in actual data vs schema
- Inconsistencies between different partitions of the same table

Run: uv run python scripts/debug/audit_schema_consistency.py
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq
import pyarrow.types as pat

# Types
PA_TYPE_TO_PY = {
    pat.is_float64: "float64",
    pat.is_float32: "float32",
    pat.is_int64: "int64",
    pat.is_int32: "int32",
    pat.is_int16: "int16",
    pat.is_int8: "int8",
    pat.is_string: "string",
    pat.is_large_string: "string",
    pat.is_date32: "date",
    pat.is_date64: "date",
    pat.is_timestamp: "datetime64[ns]",
    pat.is_boolean: "bool",
}

def arrow_type_name(t):
    for check_fn, name in PA_TYPE_TO_PY.items():
        if check_fn(t):
            return name
    return str(t)

DATA_DIR = "data_cache/market_data"
REPORT_DIR = "data_cache/temp/audit"
os.makedirs(REPORT_DIR, exist_ok=True)
TS = datetime.now().strftime("%Y%m%d_%H%M%S")
RESULTS = []

def log(m):
    RESULTS.append(m)
    print(m)

# ── Load canonical schemas from core/schemas/ ─────────────

def load_schemas():
    """Import CacheTable definitions from core/schemas/*.py"""
    schemas = {}
    schema_dir = Path("analysis_v2/core/schemas")
    for fpath in sorted(schema_dir.glob("*.py")):
        if fpath.name.startswith("_"):
            continue
        spec = importlib.util.spec_from_file_location(fpath.stem, fpath)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception as e:
            log(f"  WARN: Could not load {fpath.name}: {e}")
            continue
        for name in dir(mod):
            obj = getattr(mod, name)
            if hasattr(obj, "name") and hasattr(obj, "schema"):
                # It's a CacheTable-like object
                schemas[obj.name] = {
                    "table_name": obj.name,
                    "partition_by": getattr(obj, "partition_by", None),
                    "schema": getattr(obj, "schema", {}),
                    "storage_layer": getattr(obj, "storage_layer", None),
                    "src_file": fpath.name,
                }
    return schemas

# ── Compare schema vs parquet ────────────────────────────────

def clean_type_name(t):
    """Convert pyarrow type to lowercase string name."""
    s = str(t).lower()
    # Simplify compound types
    if "timestamp" in s:
        return "timestamp"
    if "date" in s:
        return "date"
    if "double" in s or "float64" in s:
        return "float64"
    if "float" in s:
        return "float64"
    if "int64" in s:
        return "int64"
    if "string" in s or "large_string" in s or "utf8" in s:
        return "string"
    if "bool" in s:
        return "bool"
    return s

def audit_table(table_name, canonical, layers_to_check):
    """Check if actual parquet data matches canonical schema."""
    row = {"table": table_name, "issues": []}
    
    layer_base = None
    for layer in layers_to_check:
        bp = os.path.join(DATA_DIR, layer, table_name)
        if os.path.isdir(bp):
            layer_base = bp
            row["layer"] = layer
            break
    
    if not layer_base:
        row["status"] = "not_found"
        return row

    # Get one sample parquet file
    sample_paths = []
    dirs = sorted(os.listdir(layer_base)) if os.path.isdir(layer_base) else []
    for d in dirs[:5]:  # Check first 5 partitions
        sp = os.path.join(layer_base, d)
        if os.path.isdir(sp):
            for f in os.listdir(sp):
                if f.endswith(".parquet"):
                    sample_paths.append(os.path.join(sp, f))
    
    # Also check flat parquet files at table root
    for f in os.listdir(layer_base):
        if f.endswith(".parquet") and not os.path.isdir(os.path.join(layer_base, f)):
            sample_paths.append(os.path.join(layer_base, f))

    if not sample_paths:
        row["status"] = "empty"
        return row

    # Read file schemas
    schemas_seen = []
    pa_types_seen = {}
    for sp in sample_paths:
        try:
            pf = pq.ParquetFile(sp)
            cols = {c.name: c.type for c in pf.schema_arrow}
            if cols not in schemas_seen:
                schemas_seen.append(cols)
            for cn, ct in cols.items():
                if cn not in pa_types_seen:
                    pa_types_seen[cn] = ct
        except Exception as e:
            row["issues"].append(f"read_error:{sp}::{e}")

    row["parquet_schemas"] = [{k: str(v) for k, v in s.items()} for s in schemas_seen]
    row["schema_variants"] = len(schemas_seen)
    
    # Compare with canonical schema
    canonical_fields = canonical.get("schema", {})
    partition_by = canonical.get("partition_by")
    canonical_names = set(canonical_fields.keys())
    
    # Fields in parquet but not in canonical (excluding partition key and _source)
    all_parquet_names = set()
    for s in schemas_seen:
        all_parquet_names.update(s.keys())
    
    extra_in_data = all_parquet_names - canonical_names - {partition_by} if partition_by else all_parquet_names - canonical_names - {"_source"}
    if extra_in_data:
        row["issues"].append(f"extra_fields:{sorted(extra_in_data)}")
    
    # Fields in canonical but not in parquet (excluding partition key and _source)
    missing_from_data = canonical_names - all_parquet_names - {partition_by, "_source"} if partition_by else canonical_names - all_parquet_names - {"_source"}
    if missing_from_data:
        row["issues"].append(f"missing_fields:{sorted(missing_from_data)}")
    
    # Type mismatches for common fields
    common_fields = canonical_names & all_parquet_names - {"_source"}
    if partition_by and partition_by in canonical_names:
        common_fields -= {partition_by}
    
    type_issues = []
    for fname in sorted(common_fields):
        if fname not in canonical_fields:
            continue
        expected_type = clean_type_name(canonical_fields[fname])
        if fname in pa_types_seen:
            actual_type = clean_type_name(pa_types_seen[fname])
            if expected_type != actual_type:
                type_issues.append(f"{fname}:expected={expected_type},actual={actual_type}")
    
    if type_issues:
        row["issues"].append(f"type_mismatch:{type_issues}")
    
    row["status"] = "clean" if not row["issues"] else "has_issues"
    row["total_issues"] = len(row["issues"])
    return row


def main():
    log(f"Schema Consistency Audit — {TS}")
    log(f"{'='*60}")
    
    # Load canonical schemas
    log("\nLoading canonical schemas from core/schemas/...")
    schemas = load_schemas()
    log(f"Loaded {len(schemas)} schema definitions")
    
    # Map table name → canonical schema
    # Check which tables exist on disk
    table_map = {}
    for layer in ["daily", "quarterly", "event", "meta"]:
        base = os.path.join(DATA_DIR, layer)
        if not os.path.isdir(base):
            continue
        for tname in sorted(os.listdir(base)):
            if tname.startswith("_"):
                continue
            table_map[tname] = table_map.get(tname, []) + [layer]
    
    log(f"\nChecking {len(table_map)} tables on disk against {len(schemas)} canonical schemas...")
    
    # Schema-defined tables not on disk
    defined_but_missing = set(schemas.keys()) - set(table_map.keys())
    if defined_but_missing:
        log(f"\nTables defined in schema but missing from data_cache:")
        for t in sorted(defined_but_missing):
            log(f"  - {t} (defined in {schemas[t]['src_file']})")
    
    results = []
    for table_name, layers in sorted(table_map.items()):
        if table_name in schemas:
            r = audit_table(table_name, schemas[table_name], layers)
            results.append(r)
            if r["status"] == "has_issues":
                log(f"\n  ✗ {table_name} ({r.get('layer', '?')}): {r['total_issues']} issues")
                for issue in r["issues"]:
                    log(f"      - {issue}")
    
    # Tables on disk but not in schema (no canonical reference)
    on_disk_not_defined = set(table_map.keys()) - set(schemas.keys())
    if on_disk_not_defined:
        log(f"\nTables in cache but NOT defined in core/schemas/:")
        for t in sorted(on_disk_not_defined):
            log(f"  - {t} ({', '.join(table_map[t])})")
    
    # Summary
    clean_count = sum(1 for r in results if r["status"] == "clean")
    issue_count = sum(1 for r in results if r["status"] == "has_issues")
    
    log(f"\n{'='*60}")
    log(f"SUMMARY")
    log(f"{'='*60}")
    log(f"  Schema definitions:        {len(schemas)}")
    log(f"  Tables on disk:            {len(table_map)}")
    log(f"  Tables matching schema:    {clean_count}")
    log(f"  Tables with issues:        {issue_count}")
    log(f"  Tables not in schema:      {len(on_disk_not_defined)}")
    log(f"  Schema-defined not on disk:{len(defined_but_missing)}")
    
    # Save report
    report = {
        "timestamp": TS,
        "schema_defined_total": len(schemas),
        "tables_on_disk": len(table_map),
        "clean_tables": clean_count,
        "tables_with_issues": issue_count,
        "tables_not_in_schema": sorted(on_disk_not_defined),
        "schema_defined_not_on_disk": sorted(defined_but_missing),
        "issues": {r["table"]: r["issues"] for r in results if r["status"] == "has_issues"},
        "table_details": {r["table"]: {
            "layer": r.get("layer"),
            "status": r.get("status"),
            "schema_variants": r.get("schema_variants", 0),
            "parquet_schemas": r.get("parquet_schemas", []),
        } for r in results},
    }
    
    report_path = os.path.join(REPORT_DIR, f"schema_audit_{TS}.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    log(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
