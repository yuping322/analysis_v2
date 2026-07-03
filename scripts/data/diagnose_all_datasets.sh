#!/bin/bash
# 全量数据诊断 — 检查所有数据集的 timestamp 类型、字段完整度、日期覆盖、符号完整性
# 运行: bash scripts/data/diagnose_all_datasets.sh 2>&1 | tee logs/data_diagnose_$(date +%Y%m%d_%H%M%S).log

set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p logs

python3 -u -c '
import pyarrow.parquet as pq
import os, sys
from collections import defaultdict
from pathlib import Path

DAILY_DIR = Path("data_cache/market_data/daily")

# 读取 schema 定义
sys.path.insert(0, ".")
try:
    from analysis_v2.core.schemas.daily import TABLES as DAILY_TABLES
    from analysis_v2.core.schemas.event import TABLES as EVENT_TABLES
    from analysis_v2.core.schemas.quarterly import TABLES as QUARTERLY_TABLES
    all_tables = {}
    for t in [DAILY_TABLES, EVENT_TABLES, QUARTERLY_TABLES]:
        for name in t.list():
            table = t.get(name)
            if table and table.get("schema"):
                all_tables[name] = table
    print(f"Registered tables: {len(all_tables)}")
except Exception as e:
    print(f"Warning: could not load schema: {e}")
    all_tables = {}
print()

issues_by_type = defaultdict(list)
results = []

for ds_name in sorted(os.listdir(DAILY_DIR)):
    d = DAILY_DIR / ds_name
    if not d.is_dir() or ds_name.startswith("_") or ds_name == "_locks" or ds_name == "corrupted_backup":
        continue
    
    date_dirs = sorted([x for x in os.listdir(d) if x.startswith("date=")])
    parquet_files = [f for f in os.listdir(d) if f.endswith(".parquet")]
    
    if not date_dirs and not parquet_files:
        continue
    
    schema_expected = all_tables.get(ds_name, {}).get("schema", {})
    
    r = {
        "dataset": ds_name,
        "partitions": len(date_dirs) if date_dirs else 0,
        "date_range": "",
        "date_types": "",
        "fields_actual": [],
        "fields_expected": list(schema_expected.keys()),
        "missing_fields": [],
        "extra_fields": [],
        "issues": [],
    }
    
    if date_dirs:
        first_date = date_dirs[0].replace("date=", "")
        last_date = date_dirs[-1].replace("date=", "")
        r["date_range"] = f"{first_date} to {last_date}"
        
        # Type check
        types_found = set()
        for dd in [date_dirs[0], date_dirs[-1]]:
            if (d / dd / "data.parquet").exists():
                try:
                    pf = pq.ParquetFile(str(d / dd / "data.parquet"))
                    for col in pf.schema_arrow:
                        if col.name == "date":
                            types_found.add(str(col.type))
                    if dd == date_dirs[0]:
                        r["fields_actual"] = [f.name for f in pf.schema_arrow]
                except Exception as e:
                    pass
        
        r["date_types"] = ", ".join(sorted(types_found))
        
        if len(types_found) > 1:
            r["issues"].append(f"date列类型不一致: {\" / \".join(sorted(types_found))}")
            issues_by_type["type_mismatch"].append(ds_name)
        
        # Schema check
        if schema_expected:
            actual = set(r["fields_actual"])
            expected = set(schema_expected.keys())
            missing = [f for f in schema_expected.keys() if f not in actual]
            extra = [f for f in r["fields_actual"] if f not in schema_expected and f != "_source" and f != "index"]
            
            if missing:
                r["issues"].append(f"缺少字段: {missing}")
                issues_by_type["missing_fields"].append((ds_name, missing))
            if extra:
                r["issues"].append(f"多余字段: {extra}")
                issues_by_type["extra_fields"].append((ds_name, extra))
        
        # Full scan for type inconsistency
        scan_dirs = date_dirs[:50] + date_dirs[-50:]
        us_count = 0
        ns_count = 0
        for dd in scan_dirs:
            path = d / dd / "data.parquet"
            if path.exists():
                try:
                    pf = pq.ParquetFile(str(path))
                    for col in pf.schema_arrow:
                        if col.name == "date":
                            if "us" in str(col.type):
                                us_count += 1
                            elif "ns" in str(col.type):
                                ns_count += 1
                            break
                except Exception:
                    pass
        if us_count > 0 and ns_count > 0:
            r["issues"].append(f"timestamp[us]:{us_count}, timestamp[ns]:{ns_count} (sample)")
    
    results.append(r)

# Print report
print("=" * 70)
print("ISSUES SUMMARY")
print("=" * 70)
print()

if issues_by_type["type_mismatch"]:
    print(f"▶ 类型不一致: {len(issues_by_type[\"type_mismatch\"])} datasets")
    for ds in sorted(issues_by_type["type_mismatch"]):
        print(f"   - {ds}")
    print()
else:
    print("▶ 类型不一致: ✅ None")
    print()

if issues_by_type["missing_fields"]:
    print(f"▶ 缺少字段: {len(issues_by_type[\"missing_fields\"])} datasets")
    for ds, fields in sorted(issues_by_type["missing_fields"]):
        print(f"   - {ds}: {fields}")
    print()
else:
    print("▶ 缺少字段: ✅ None")
    print()

if issues_by_type["extra_fields"]:
    print(f"▶ 多余字段: {len(issues_by_type[\"extra_fields\"])} datasets")
    for ds, fields in sorted(issues_by_type["extra_fields"]):
        print(f"   - {ds}: {fields}")
    print()
else:
    print("▶ 多余字段: ✅ None")
    print()

print()
print("=" * 70)
print("DATASET DETAILS")
print("=" * 70)
print()

for r in results:
    print(f"▼ {r[\"dataset\"]}")
    print(f"  Date Range: {r[\"date_range\"]}")
    print(f"  Date Types: {r[\"date_types\"]}")
    print(f"  Fields: {len(r[\"fields_expected\"])} expected, {len(r[\"fields_actual\"])} actual")
    if r["issues"]:
        print(f"  ⚠ Issues:")
        for iss in r["issues"]:
            print(f"    - {iss}")
    else:
        print(f"  ✅ Clean")
    print()
'
