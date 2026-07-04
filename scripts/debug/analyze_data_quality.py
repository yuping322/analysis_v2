#!/usr/bin/env python3
"""
全面数据质量分析脚本 — 扫描所有108张表的字段一致性、行数、日期范围
与 schema 对比，找出字段不匹配、缺失表、类型不一致等问题。

不修改任何数据，只读分析。
"""

import logging, os, sys, time
from datetime import datetime
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("data_quality")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa

from analysis_v2.core.schemas.base import TABLES

MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data"
REPORT_DIR = MARKET_DATA.parent / "temp" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

results = []   # (table, status, detail)
field_issues = []

def check_table(tbl_name):
    ct = TABLES.get_or_none(tbl_name)
    if ct is None:
        results.append((tbl_name, "NO_SCHEMA", "Not in registry"))
        return
    
    td = MARKET_DATA / ct.storage_layer / tbl_name
    if not td.exists():
        results.append((tbl_name, "MISSING", "No directory"))
        return
    
    parts = sorted([p for p in td.iterdir() if p.is_dir() and "=" in p.name])
    if not parts:
        results.append((tbl_name, "EMPTY_DIR", "Empty directory"))
        return
    
    # Sample up to 20 partitions to check schema consistency
    schemas = {}
    total_rows = 0
    date_range = [None, None]
    sampled = 0
    
    for p in parts[:20]:
        parqs = sorted(p.glob("*.parquet"))
        if not parqs:
            continue
        try:
            pf = pq.ParquetFile(parqs[0])
            cols = [(pf.schema_arrow.field(i).name, str(pf.schema_arrow.field(i).type)) for i in range(len(pf.schema_arrow))]
            meta = pf.metadata
            rows = meta.num_rows if meta else 0
            total_rows += rows
            sampled += 1
            
            col_key = tuple(sorted(cols))
            schemas.setdefault(col_key, {"count": 0, "example_file": str(parqs[0])})
            schemas[col_key]["count"] += 1
            
            # Track date range from partition name
            if rows > 0:
                pname = p.name.split("=", 1)[1] if "=" in p.name else ""
                try:
                    dt = datetime.strptime(pname[:10], "%Y-%m-%d") if pname else None
                    if dt:
                        if date_range[0] is None or dt < date_range[0]:
                            date_range[0] = dt
                        if date_range[1] is None or dt > date_range[1]:
                            date_range[1] = dt
                except ValueError:
                    pass
        except Exception as e:
            schemas["ERROR"] = {"count": 1, "example_file": str(parqs[0]), "error": str(e)}
    
    if not schemas:
        results.append((tbl_name, "EMPTY_DIR", "No parquet files"))
        return
    
    # Check schema consistency
    expected = set(ct.schema.keys())
    
    if len(schemas) > 1 and "ERROR" not in schemas:
        # Multiple schemas found
        schema_variants = []
        for col_key, info in schemas.items():
            col_names = [c[0] for c in col_key]
            col_types = dict(col_key)
            missing = expected - set(col_names)
            extra = set(col_names) - expected
            schema_variants.append({
                "file_count": info["count"],
                "columns": col_names,
                "missing": list(missing),
                "extra": list(extra),
                "example": info["example_file"],
            })
        
        # Check if any variant has all expected columns
        any_full = any(len(v["missing"]) == 0 for v in schema_variants)
        
        if any_full and len(schema_variants) > 1:
            status = "WARN"
            detail = f"{sampled} samples, {total_rows} rows, {len(schemas)} schema variants, some incomplete"
        elif not any_full:
            status = "BROKEN"
            detail = f"{sampled} samples, {total_rows} rows, {len(schemas)} schema variants, NONE match schema"
        else:
            status = "OK"
            detail = f"{sampled} samples, {total_rows} rows, consistent"
        
        for v in schema_variants:
            if v["missing"] or v["extra"]:
                field_issues.append((tbl_name, v["missing"], v["extra"], v["example"]))
        
        dr = f"{date_range[0].strftime('%Y-%m-%d')}~{date_range[1].strftime('%Y-%m-%d')}" if date_range[0] else "N/A"
        results.append((tbl_name, status, f"{detail}, dates:{dr}"))
        
    elif len(schemas) == 1:
        col_key = list(schemas.keys())[0]
        col_names = [c[0] for c in col_key]
        missing = expected - set(col_names)
        extra = set(col_names) - expected
        
        if missing or extra:
            status = "WARN"
            field_issues.append((tbl_name, list(missing), list(extra), schemas[col_key]["example_file"]))
        else:
            status = "OK"
        
        dr = f"{date_range[0].strftime('%Y-%m-%d')}~{date_range[1].strftime('%Y-%m-%d')}" if date_range[0] else "N/A"
        results.append((tbl_name, status, f"{sampled} samples, {total_rows} rows, dates:{dr}"))
    else:
        results.append((tbl_name, "BROKEN", str(schemas)))

# Main
all_tables = sorted(TABLES.list_all().keys())
logger.info(f"Scanning {len(all_tables)} tables...")

for tbl in all_tables:
    check_table(tbl)

# Generate report
lines = []
lines.append("# 全面数据质量分析报告")
lines.append(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
lines.append(f"")

ok_count = sum(1 for r in results if r[1] == "OK")
warn_count = sum(1 for r in results if r[1] == "WARN")
missing_count = sum(1 for r in results if r[1] == "MISSING")
broken_count = sum(1 for r in results if r[1] == "BROKEN")
empty_count = sum(1 for r in results if r[1] == "EMPTY_DIR")
no_schema = sum(1 for r in results if r[1] == "NO_SCHEMA")

lines.append(f"## 汇总")
lines.append(f"- 注册表: {len(all_tables)}")
lines.append(f"- OK: {ok_count}  |  WARN: {warn_count}  |  MISSING: {empty_count + missing_count}  |  BROKEN: {broken_count}  |  NO_SCHEMA: {no_schema}")
lines.append(f"")

if field_issues:
    lines.append(f"## 字段一致性警告 ({len(field_issues)} 个)")
    lines.append(f"")
    lines.append(f"| 表名 | 缺失字段 | 多余字段 | 示例文件 |")
    lines.append(f"|------|---------|---------|---------|")
    for tbl, missing, extra, example in field_issues:
        m_str = ", ".join(missing) if missing else "-"
        e_str = ", ".join(extra) if extra else "-"
        short_ex = example.replace(str(PROJECT_ROOT)+"/", "")
        lines.append(f"| {tbl} | {m_str} | {e_str} | {short_ex} |")

if missing_count > 0 or empty_count > 0:
    lines.append(f"")
    lines.append(f"## 缺失/空表")
    for r in results:
        if r[1] in ("MISSING", "EMPTY_DIR"):
            lines.append(f"- **{r[0]}**: {r[2]}")

if broken_count > 0:
    lines.append(f"")
    lines.append(f"## 损坏表")
    for r in results:
        if r[1] == "BROKEN":
            lines.append(f"- **{r[0]}**: {r[2]}")

lines.append(f"")
lines.append(f"## 详细清单")
lines.append(f"")
lines.append(f"| 表名 | 状态 | 详情 |")
lines.append(f"|------|------|------|")
for tbl, status, detail in results:
    lines.append(f"| {tbl} | {status} | {detail} |")

report = "\n".join(lines)
report_file = REPORT_DIR / f"data_quality_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
with open(report_file, "w") as f:
    f.write(report)

print(report)
logger.info(f"Report saved to {report_file}")
