#!/usr/bin/env python3
"""
Final data verification and comprehensive report.
Stores news_sources data and verifies all 108 tables.
"""
from __future__ import annotations

import logging, os, sys
from pathlib import Path

os.environ["ANALYSIS_LOG_LEVEL"] = "WARNING"
logging.basicConfig(level=logging.WARNING)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
from datetime import date

from analysis_v2.core.schemas.base import TABLES
from analysis_v2.data.router import AutoDataSource

REPORT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data"

results = []

def check_table(tbl_name):
    """Check if table exists, has data, and schema matches."""
    ct = TABLES.get(tbl_name)
    if ct is None:
        return ("MISSING", "Not in registry")

    td = MARKET_DATA / ct.storage_layer / tbl_name
    if not td.exists():
        return ("MISSING", f"No directory")

    partitions = sorted([p for p in td.iterdir() if p.is_dir()])
    if not partitions:
        return ("MISSING", "Empty directory")

    # Check a few partitions
    total_rows = 0
    schema_ok = True
    schema_issues = []
    checked = 0
    for p in partitions[:5]:
        pq_file = p / "data.parquet"
        if not pq_file.exists():
            schema_issues.append(f"Missing data.parquet in {p.name}")
            continue
        try:
            pf = pq.ParquetFile(pq_file)
            names = pf.schema_arrow.names
            total_rows += pf.metadata.num_rows
            checked += 1

            # Check for canonical column compliance
            expected_cols = set(ct.schema.keys())
            actual_cols = set(names)
            missing = expected_cols - actual_cols
            extra = actual_cols - expected_cols
            if missing:
                schema_issues.append(f"Missing cols in {p.name}: {missing}")
            if extra:
                schema_issues.append(f"Extra cols in {p.name}: {extra}")
        except Exception as e:
            schema_issues.append(f"Read error in {p.name}: {e}")

    if not checked:
        return ("BROKEN", f"No readable partitions")

    if schema_issues:
        return ("WARN", f"{total_rows} rows, schema issues: {'; '.join(schema_issues[:3])}")

    return ("OK", f"{total_rows} rows across {len(partitions)} partitions")


# Store news_sources
print("=== Storing news_sources ===")
try:
    ds = AutoDataSource()
    result = ds.get_news_sources()
    if result is not None and not result.empty:
        tbl = pa.Table.from_pandas(result)
        meta_dir = MARKET_DATA / "meta" / "news_sources"
        meta_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(tbl, meta_dir / "data.parquet")
        print(f"  Stored {len(result)} rows")
    else:
        print("  No data to store")
except Exception as e:
    print(f"  Failed: {e}")

# Store stock_hot_rank if possible
print("\n=== Trying stock_hot_rank ===")
try:
    result = ds.get_stock_hot_rank()
    if result is not None and not result.empty:
        hot_dir = MARKET_DATA / "daily" / "stock_hot_rank" / f"date={date.today().isoformat()}"
        hot_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(result), hot_dir / "data.parquet")
        print(f"  Stored {len(result)} rows")
    else:
        print("  No data")
except Exception as e:
    print(f"  Failed: {e}")

# Verify all tables
print("\n=== Verifying all 108 tables ===")
all_tables = sorted(TABLES.list_all().keys())
for tbl_name in all_tables:
    status, detail = check_table(tbl_name)
    results.append((tbl_name, status, detail))

# Generate report
ok_count = sum(1 for _, s, _ in results if s == "OK")
warn_count = sum(1 for _, s, _ in results if s == "WARN")
missing_count = sum(1 for _, s, _ in results if s == "MISSING")
broken_count = sum(1 for _, s, _ in results if s == "BROKEN")

lines = [
    "# 数据最终验证报告\n",
    f"**生成时间**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
    f"\n## 总览\n",
    f"- **注册表**: {len(all_tables)}",
    f"- ✅ **正常**: {ok_count}",
    f"- ⚠️ **有警告**: {warn_count}",
    f"- ❌ **缺失**: {missing_count}",
    f"- 💔 **损坏**: {broken_count}",
    f"\n## ⚠️ 警告表\n",
]

warn_tables = [(n, d) for n, s, d in results if s == "WARN"]
if warn_tables:
    for n, d in warn_tables:
        lines.append(f"- **{n}**: {d}")
else:
    lines.append("- 无")

lines.append(f"\n## ❌ 缺失表\n")
missing_tables = [(n, d) for n, s, d in results if s == "MISSING"]
for n, d in missing_tables:
    lines.append(f"- **{n}**: {d}")

lines.append(f"\n## 💔 损坏表\n")
broken_tables = [(n, d) for n, s, d in results if s == "BROKEN"]
for n, d in broken_tables:
    lines.append(f"- **{n}**: {d}")

report_path = REPORT_DIR / "final_verify_report.md"
report_path.write_text("\n".join(lines))

print(f"\n{'='*50}")
print(f"✅ OK: {ok_count}  ⚠️ WARN: {warn_count}  ❌ MISSING: {missing_count}  💔 BROKEN: {broken_count}")
print(f"Report: {report_path}")
print(f"{'='*50}")
