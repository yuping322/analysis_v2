#!/usr/bin/env python3
"""
Deep data audit for data_cache/market_data/daily/

For every table:
  1. Date range & partition count
  2. Schema consistency across all partitions
  3. Type inconsistencies (mixed date vs timestamp, string vs float, etc.)
  4. Missing/extra columns across partitions
  5. Duplicate column names
  6. Empty partitions or missing data.parquet
  7. Recency assessment

Usage: uv run python3 scripts/data/deep_data_audit.py [--quick] [--verbose]
"""

from __future__ import annotations

import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent.parent
DDIR = ROOT / "data_cache" / "market_data" / "daily"
QUICK = "--quick" in sys.argv  # Only sample, don't scan all partitions
VB = "--verbose" in sys.argv

today = datetime.now()  # Will use audit date


def log(m=""):
    print(m, flush=True)


def get_tables():
    """List all table directories, excluding . and meta files."""
    tables = []
    for e in sorted(DDIR.iterdir()):
        if e.is_dir() and not e.name.startswith("."):
            tables.append(e.name)
        elif e.is_file() and e.suffix == ".parquet":
            # Top-level parquet files (rare)
            pass
    return sorted(tables)


def scan_table(tname: str) -> dict:
    """Scan a table and return its audit results."""
    tdir = DDIR / tname
    result = {
        "table": tname,
        "path": str(tdir),
        "partitions": 0,
        "first_date": None,
        "last_date": None,
        "total_rows_est": 0,
        "schemas": {},
        "type_conflicts": [],
        "missing_col_conflicts": [],
        "extra_col_conflicts": [],
        "duplicate_cols": [],
        "empty_partitions": [],
        "missing_data_parquet": [],
        "date_type_conflicts": [],
        "errors": [],
        "has_data_parquet_consolidated": True,
    }

    partitions = sorted([p for p in tdir.iterdir() if p.name.startswith("date=")])
    if not partitions:
        # Maybe no partitioned format
        return empty_table_result(tname, tdir)

    result["partitions"] = len(partitions)

    # Collect schema info from all partitions
    schemas_seen = {}
    col_sets = {}
    date_types_seen = set()

    # Sample or scan all
    parts_to_scan = (
        partitions
        if not QUICK
        else (partitions[:50] + (partitions[-10:] if len(partitions) > 50 else []))
    )
    parts_to_scan = sorted(set(parts_to_scan))

    for p in parts_to_scan:
        ds = p.name.replace("date=", "")
        if result["first_date"] is None:
            result["first_date"] = ds
        result["last_date"] = ds

        # Check if data.parquet exists
        dp = p / "data.parquet"
        if not dp.exists():
            # Could have multiple .parquet files (like per-industry format)
            parquet_files = sorted([f for f in p.iterdir() if f.suffix == ".parquet"])
            if not parquet_files:
                result["missing_data_parquet"].append(ds)
                result["empty_partitions"].append(ds)
                continue
            # Check if all files are individual per-entity parquet (not consolidated)
            if len(parquet_files) > 1:
                result["has_data_parquet_consolidated"] = False
            # Read first file for schema
            pf = pq.ParquetFile(parquet_files[0])
        else:
            try:
                pf = pq.ParquetFile(dp)
            except Exception as e:
                result["errors"].append(f"{ds}: {e}")
                continue

        schema = pf.schema_arrow
        nrows = pf.metadata.num_rows if pf.metadata else 0
        result["total_rows_est"] += nrows

        col_names = tuple(schema.names)
        schema_key = str(schema)  # Full schema as string key

        # Check for duplicate column names
        name_counts = defaultdict(int)
        for n in schema.names:
            name_counts[n] += 1
        dupes = [n for n, c in name_counts.items() if c > 1]
        if dupes:
            result["duplicate_cols"].append((ds, dupes))

        # Track per-column types
        for i in range(len(schema.names)):
            nm = schema.names[i]
            tp = str(schema.field(i).type)
            if nm not in result["schemas"]:
                result["schemas"][nm] = set()
            result["schemas"][nm].add(tp)

        # Track column presence
        if col_names not in col_sets:
            col_sets[col_names] = []
        col_sets[col_names].append(ds)

        # Track date column type specifically
        for i in range(len(schema.names)):
            if schema.names[i] == "date":
                date_types_seen.add(str(schema.field(i).type))

    # Analyze column presence
    if len(col_sets) > 1:
        # Find the majority columns set
        majority = max(col_sets.values(), key=len)
        minority_sets = {k: v for k, v in col_sets.items() if v != majority}
        for cols, dates in minority_sets.items():
            result["missing_col_conflicts"].append(
                {
                    "columns": list(cols),
                    "partitions": dates,
                }
            )

    # Analyze type conflicts (same column, different types)
    for col_name, types in result["schemas"].items():
        if len(types) > 1:
            result["type_conflicts"].append(
                {"column": col_name, "types": sorted(types)}
            )

    # Check date type consistency
    if len(date_types_seen) > 1:
        result["date_type_conflicts"] = sorted(date_types_seen)

    # Check for empty partitions
    for p in partitions:
        dp = p / "data.parquet"
        if dp.exists():
            try:
                pf = pq.ParquetFile(dp)
                if pf.metadata.num_rows == 0:
                    result["empty_partitions"].append(p.name.replace("date=", ""))
            except:
                pass
        else:
            parquet_files = [f for f in p.iterdir() if f.suffix == ".parquet"]
            if not parquet_files:
                result["empty_partitions"].append(p.name.replace("date=", ""))

    return result


def empty_table_result(tname, tdir):
    """Return result for a table with no partitions or unusual structure."""
    # Check for top-level parquet files
    flat_files = sorted(
        [
            f
            for f in tdir.iterdir()
            if f.suffix == ".parquet" and not f.name.startswith(".")
        ]
    )
    return {
        "table": tname,
        "path": str(tdir),
        "partitions": 0,
        "first_date": None,
        "last_date": None,
        "total_rows_est": 0,
        "schemas": {},
        "type_conflicts": [],
        "missing_col_conflicts": [],
        "extra_col_conflicts": [],
        "duplicate_cols": [],
        "empty_partitions": [],
        "missing_data_parquet": [],
        "date_type_conflicts": [],
        "errors": [],
        "flat_files": [str(f.relative_to(DDIR)) for f in flat_files],
        "has_data_parquet_consolidated": True,
    }


def assess_recency(result):
    """Assess data recency based on last_date."""
    if result["last_date"] is None:
        return "no data"
    ld = datetime.strptime(result["last_date"], "%Y-%m-%d")
    days_old = (today - ld).days
    if days_old <= 3:
        return f"fresh ({days_old}d old)"
    if days_old <= 14:
        return f"recent ({days_old}d old)"
    if days_old <= 60:
        return f"stale ({days_old}d old)"
    return f"very stale ({days_old}d old)"


def score_table(result):
    """Score table health: 0-10."""
    score = 10
    if result.get("type_conflicts"):
        score -= 3
    if result.get("missing_col_conflicts"):
        score -= 2
    if result.get("duplicate_cols"):
        score -= 3
    if result.get("empty_partitions"):
        score -= 1
    if result.get("date_type_conflicts"):
        score -= 1
    if result.get("missing_data_parquet"):
        score -= 2
    if result.get("errors"):
        score -= 2
    if not result.get("has_data_parquet_consolidated"):
        score -= 2
    if result.get("partitions") == 0 and not result.get("flat_files"):
        score = 0
    # Clamp
    return max(0, min(10, score))


def print_results(results):
    """Print formatted audit results grouped by health."""
    log(f"{'=' * 90}")
    log(f"  DEEP DATA AUDIT — {today.strftime('%Y-%m-%d %H:%M')}")
    log(f"{'=' * 90}")
    log()

    # Score each table
    for r in results:
        r["score"] = score_table(r)
        r["recency"] = assess_recency(r)

    # Group by health
    healthy = [r for r in results if r["score"] >= 8]
    warning = [r for r in results if 5 <= r["score"] < 8]
    broken = [r for r in results if r["score"] < 5]

    log(
        f"Tables: {len(results)} total | "
        f"{len(healthy)} healthy | {len(warning)} warning | {len(broken)} broken"
    )
    log()

    # ── Broken ──
    if broken:
        log(f"{'─' * 40}  BROKEN  {'─' * 40}")
        for r in broken:
            issues = []
            if r.get("type_conflicts"):
                issues.append(f"type_conflicts({len(r['type_conflicts'])})")
            if r.get("missing_col_conflicts"):
                issues.append(f"col_mismatch({len(r['missing_col_conflicts'])})")
            if r.get("duplicate_cols"):
                issues.append(f"dup_cols({len(r['duplicate_cols'])})")
            if r.get("errors"):
                issues.append(f"errors({len(r['errors'])})")
            if not r.get("has_data_parquet_consolidated"):
                issues.append("unconsolidated")
            if r.get("flat_files"):
                issues.append("flat(not_partitioned)")
            if r["partitions"] == 0:
                issues.append("no_data")
            log(
                f"  [ {r['score']}/10 ] {r['table']:35s} {r['partitions']:4d} partitions  "
                f"{r['first_date'] or 'N/A'} → {r['last_date'] or 'N/A'}  "
                f"({r['recency']})"
            )
            log(f"         Issues: {', '.join(issues)}")
            if VB:
                for tc in r.get("type_conflicts", []):
                    log(f"           type: {tc['column']} = {tc['types']}")
                for mc in r.get("missing_col_conflicts", []):
                    log(
                        f"           cols mismatch {mc['columns']} at {mc['partitions'][:3]}"
                    )
                for dc, cols in r.get("duplicate_cols", []):
                    log(f"           dup cols {cols} at {dc}")
            log()

    # ── Warning ──
    if warning:
        log(f"{'─' * 40}  WARNING  {'─' * 40}")
        for r in warning:
            issues = []
            if r.get("type_conflicts"):
                issues.append(f"type_conflicts({len(r['type_conflicts'])})")
            if r.get("empty_partitions"):
                issues.append(f"empty({len(r['empty_partitions'])})")
            if r.get("date_type_conflicts"):
                issues.append("date_type_mixed")
            if r.get("missing_data_parquet"):
                issues.append(f"missing_pq({len(r['missing_data_parquet'])})")
            log(
                f"  [ {r['score']}/10 ] {r['table']:35s} {r['partitions']:4d} partitions  "
                f"{r['first_date'] or 'N/A'} → {r['last_date'] or 'N/A'}  "
                f"({r['recency']})"
            )
            if issues:
                log(f"         Issues: {', '.join(issues)}")
            if VB:
                for tc in r.get("type_conflicts", []):
                    log(f"           type: {tc['column']} = {tc['types']}")
            log()

    # ── Healthy ──
    if healthy:
        log(f"{'─' * 40}  HEALTHY  {'─' * 40}")
        for r in healthy:
            if r.get("empty_partitions"):
                status = f"warn: {len(r['empty_partitions'])} empty"
            elif r.get("missing_data_parquet"):
                status = f"warn: {len(r['missing_data_parquet'])} missing pq"
            else:
                status = "ok"
            log(
                f"  [ {r['score']}/10 ] {r['table']:35s} {r['partitions']:4d} partitions  "
                f"{r['first_date'] or 'N/A'} → {r['last_date'] or 'N/A'}  "
                f"({r['recency']})  {status}"
            )
        log()

    log(f"{'=' * 90}")
    log("  SUMMARY")
    log(f"{'=' * 90}")

    # Recency overview
    log("\nRecency:")
    for r in sorted(results, key=lambda x: x["last_date"] or "0"):
        log(f"  {r['table']:35s} last={r['last_date'] or 'N/A':12s} ({r['recency']})")

    # Tables with issues breakdown
    log("\nNext steps:")
    if broken:
        log(f"  FIX: {len(broken)} broken tables need immediate attention")
    if warning:
        log(f"  REVIEW: {len(warning)} tables with warnings")
    if len(healthy) == len(results):
        log("  All tables are healthy!")

    # Recency issues
    very_stale = [r for r in results if "very stale" in r.get("recency", "")]
    if very_stale:
        log(f"\n  DOWNLOAD: {len(very_stale)} very stale tables may need fresh data")


def main():
    tables = get_tables()
    log(f"Found {len(tables)} tables to audit\n")

    results = []
    for i, tname in enumerate(tables):
        if VB:
            log(f"[{i + 1}/{len(tables)}] Scanning {tname}...", end=" ")
        r = scan_table(tname)
        results.append(r)
        if VB:
            log(f"done ({r['partitions']} partitions, {r['score']}/10)")

    print_results(results)


if __name__ == "__main__":
    main()
