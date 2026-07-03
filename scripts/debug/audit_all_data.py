#!/usr/bin/env python3
"""Audit all market data for structural issues.

Scans every dataset in data_cache/market_data/ and reports:
  - Schema mismatches vs expected schema definitions
  - Symbol format inconsistencies
  - Empty/corrupted datasets
  - Data coverage gaps
  - Non-standard file formats
"""

from __future__ import annotations

import os
import sys
from datetime import datetime

import pyarrow.dataset as ds
import pyarrow.parquet as pq

# Project root detection
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)

MARKET_DATA = os.path.join(_PROJECT_ROOT, "data_cache", "market_data")

from analysis_v2.core.schemas import get_table_schema

ISSUES: list[str] = []
WARNINGS: list[str] = []
OK: list[str] = []


def _fmt(n: int) -> str:
    return f"{n:>12,}"


def scan_table(table_name: str, table_dir: str, cache_table) -> None:
    try:
        dataset = ds.dataset(table_dir, format="parquet")
        schema = dataset.schema
        actual_cols = set(schema.names)
        row_count = dataset.count_rows()
    except Exception as e:
        ISSUES.append(f"[SCAN-ERROR] {table_name}: {str(e)[:120]}")
        return

    if cache_table is not None:
        expected_cols = set(cache_table.schema.keys())
        missing = expected_cols - actual_cols
        extra = actual_cols - expected_cols
        if missing:
            WARNINGS.append(
                f"[MISSING-COL] {table_name}: missing expected columns: {sorted(missing)}"
            )
        if extra:
            WARNINGS.append(
                f"[EXTRA-COL] {table_name}: unexpected columns: {sorted(extra)}"
            )

    null_cols = [f.name for f in schema if str(f.type) == "null"]
    if null_cols:
        ISSUES.append(f"[NULL-TYPE] {table_name}: columns have null type: {null_cols}")

    if row_count == 0:
        WARNINGS.append(f"[EMPTY] {table_name}: 0 rows")

    partitions = sorted([d for d in os.listdir(table_dir) if d.startswith("date=")])
    if not partitions and row_count == 0:
        pass
    elif not partitions:
        WARNINGS.append(f"[NO-PART] {table_name}: {row_count} rows, no date= partitions")

    # Symbol format scan
    if row_count > 0 and "symbol" in actual_cols:
        try:
            if partitions:
                sample_parts = [partitions[0], partitions[-1]]
            else:
                sample_parts = [table_dir]

            formats_found: set[str] = set()
            for part in sample_parts:
                if partitions:
                    fp = os.path.join(table_dir, part, "data.parquet")
                else:
                    fp = os.path.join(table_dir, "premium_regime.parquet")
                    if not os.path.isfile(fp):
                        continue
                try:
                    pf = pq.ParquetFile(fp)
                    t = pf.read(columns=["symbol"])
                    for sym in t.column("symbol").to_pylist()[:20]:
                        if not sym:
                            continue
                        sym_str = str(sym)
                        if "." in sym_str:
                            suff = sym_str.split(".")[-1]
                            formats_found.add(f"dot_{suff.lower()}")
                        elif len(sym_str) >= 2 and sym_str[:2].islower():
                            formats_found.add(f"prefix_{sym_str[:2]}")
                        elif sym_str.isdigit():
                            formats_found.add("digit_only")
                        else:
                            formats_found.add(f"other({sym_str[:8]})")
                except Exception:
                    pass

            if len(formats_found) > 1:
                WARNINGS.append(
                    f"[SYM-FMT] {table_name}: multiple symbol formats: {formats_found}"
                )
        except Exception:
            pass

    coverage = f"rows={_fmt(row_count)}"
    if partitions:
        coverage += f" parts={len(partitions)}"
        if len(partitions) >= 2:
            coverage += f" range={partitions[0][5:15]}~{partitions[-1][5:15]}"

    if cache_table and row_count > 0 and partitions and len(partitions) < 3:
        WARNINGS.append(f"[THIN] {table_name}: only {len(partitions)} partitions ({coverage})")

    OK.append(f"[OK] {table_name:30s} {coverage}")


def scan_layer(layer_name: str, layer_path: str) -> None:
    if not os.path.isdir(layer_path):
        ISSUES.append(f"[MISSING-DIR] Storage layer not found: {layer_name}")
        return
    for table_name in sorted(os.listdir(layer_path)):
        table_dir = os.path.join(layer_path, table_name)
        if not os.path.isdir(table_dir) or table_name.startswith("_"):
            continue
        cache_table = get_table_schema(table_name)
        scan_table(table_name, table_dir, cache_table)


def scan_non_standard() -> None:
    base = os.path.join(MARKET_DATA, "daily")
    if not os.path.isdir(base):
        return
    for table_name in sorted(os.listdir(base)):
        table_dir = os.path.join(base, table_name)
        if not os.path.isdir(table_dir) or table_name.startswith("_"):
            continue
        for part in sorted(os.listdir(table_dir)):
            part_dir = os.path.join(table_dir, part)
            if not os.path.isdir(part_dir):
                # Could be a non-standard file in the root
                if part.endswith(".parquet") or part.endswith(".csv"):
                    ISSUES.append(f"[NON-STD] {table_name}/{part}: non-standard file in table root")
                continue
            files = os.listdir(part_dir)
            csv_files = [f for f in files if f.endswith(".csv")]
            if csv_files:
                ISSUES.append(f"[CSV-FILE] {table_name}/{part}: CSV file: {csv_files}")


def main():
    if not os.path.isdir(MARKET_DATA):
        print(f"ERROR: market_data not found at {MARKET_DATA}")
        sys.exit(1)

    for layer in ["daily", "event", "quarterly", "meta"]:
        scan_layer(layer, os.path.join(MARKET_DATA, layer))

    scan_non_standard()

    snap = os.path.join(MARKET_DATA, "snapshot")
    if os.path.isdir(snap):
        for name in sorted(os.listdir(snap)):
            d = os.path.join(snap, name)
            if not os.path.isdir(d):
                continue
            parts = [p for p in os.listdir(d) if p.startswith("date=")]
            OK.append(f"[OK-SNAP] {name:30s} parts={len(parts)}")

    # Print report
    print(f"=== AUDIT REPORT ===")
    print(f"OK: {len(OK)}  |  Warnings: {len(WARNINGS)}  |  Issues: {len(ISSUES)}")
    print()
    print("--- ISSUES (critical) ---")
    for i in ISSUES:
        print(f"  {i}")
    print()
    print("--- WARNINGS ---")
    for w in sorted(WARNINGS):
        print(f"  {w}")
    print()
    print("--- OK ---")
    for o in OK:
        print(f"  {o}")

    # Write to file
    report_dir = os.path.join(os.path.dirname(MARKET_DATA), "temp", "audit")
    os.makedirs(report_dir, exist_ok=True)
    rp = os.path.join(report_dir, "data_audit_report.md")
    with open(rp, "w") as f:
        f.write("# Market Data Audit Report\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n\n")
        f.write(f"**OK**: {len(OK)} | **Warnings**: {len(WARNINGS)} | **Issues**: {len(ISSUES)}\n\n")
        f.write("## Issues\n")
        for i in ISSUES:
            f.write(f"- {i}\n")
        f.write("\n## Warnings\n")
        for w in sorted(WARNINGS):
            f.write(f"- {w}\n")
        f.write("\n## OK\n")
        for o in OK:
            f.write(f"- {o}\n")
    print(f"\nReport: {rp}")


if __name__ == "__main__":
    main()
