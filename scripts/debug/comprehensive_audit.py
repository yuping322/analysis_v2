#!/usr/bin/env python3
"""Comprehensive data audit — 检查每个表的 schema、日期范围、行数、_source 列"""
import sys, os, json
from pathlib import Path
import pandas as pd

DATA_DIR = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily")
TODAY = "2026-07-03"

results = []
for table in sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir() and not d.name.startswith("_")]):
    table_dir = DATA_DIR / table
    partitions = sorted([d.name for d in table_dir.iterdir() if d.is_dir() and d.name.startswith("date=")])
    if not partitions:
        results.append({"table": table, "status": "EMPTY", "partitions": 0, "rows": 0})
        continue

    # Read schema from last partition
    last_p = partitions[-1]
    last_d = last_p.replace("date=", "")
    fp = table_dir / last_p / "data.parquet"
    if not fp.exists():
        results.append({"table": table, "status": "NO_DATA", "last_date": last_d})
        continue

    try:
        df = pd.read_parquet(fp)
        # Total row count across all partitions (sample first 10 partitions for speed)
        total_rows = 0
        total_partitions = 0
        for i, p in enumerate(partitions):
            pfp = table_dir / p / "data.parquet"
            if pfp.exists():
                try:
                    pdf = pd.read_parquet(pfp)
                    total_rows += len(pdf)
                    total_partitions += 1
                except:
                    pass
            if i > 100:  # cap for speed
                break

        first_d = partitions[0].replace("date=", "")
        cols = list(df.columns)
        has_source = "_source" in cols
        has_date = "date" in cols
        date_type = str(df["date"].dtype) if has_date else "MISSING"
        
        # Check if "_source" values exist
        source_val = df["_source"].iloc[0] if has_source and len(df) > 0 else "N/A"

        results.append({
            "table": table,
            "status": "OK",
            "partitions": len(partitions),
            "scanned_parts": total_partitions,
            "scanned_rows": total_rows,
            "last_date": last_d,
            "first_date": first_d,
            "cols": len(cols),
            "has_source": has_source,
            "source_val": source_val,
            "date_type": date_type,
            "sample_cols": cols[:10],
        })
    except Exception as e:
        results.append({"table": table, "status": f"ERROR: {e}", "last_date": last_d})

# Print summary
print(f"\n{'='*80}")
print(f"Comprehensive Data Audit — {TODAY}")
print(f"{'='*80}")
print(f"\n{'TABLE':<25} {'STATUS':<8} {'LAST_DATE':<14} {'PARTS':<6} {'ROWS':<10} {'_SRC':<5} {'DATE_TYPE':<18}")
print(f"{'-'*25} {'-'*8} {'-'*14} {'-'*6} {'-'*10} {'-'*5} {'-'*18}")

for r in results:
    tbl = r["table"]
    st = r["status"]
    ld = r.get("last_date", "")
    np = r.get("partitions", 0)
    nr = r.get("scanned_rows", 0)
    hs = "✓" if r.get("has_source") else "✗"
    dt = r.get("date_type", "")
    if st == "EMPTY":
        print(f"{tbl:<25} {'EMPTY':<8} {'':14} {np:<6} {'0':<10} {hs:<5} {dt:<18}")
    elif st == "OK":
        print(f"{tbl:<25} {'OK':<8} {ld:<14} {np:<6} {nr:<10} {hs:<5} {dt:<18}")
    else:
        print(f"{tbl:<25} {st:<8} {ld:<14} {np:<6} {nr:<10} {hs:<5}")

# Summary stats
total = len(results)
ok = sum(1 for r in results if r["status"] == "OK")
empty = sum(1 for r in results if r["status"] == "EMPTY")
no_source = sum(1 for r in results if r.get("has_source") == False and r["status"] == "OK")
stale = sum(1 for r in results if r.get("last_date", "") < "2026-06-01" and r["status"] == "OK")
print(f"\n{'='*80}")
print(f"Total: {total} | OK: {ok} | Empty: {empty} | Missing _source: {no_source} | Stale (pre-June): {stale}")
print(f"{'='*80}")

# List all stale tables
print(f"\nStale tables (last < 2026-06-01):")
for r in results:
    ld = r.get("last_date", "")
    if ld and ld < "2026-06-01":
        print(f"  {r['table']:<25} last = {ld}")
