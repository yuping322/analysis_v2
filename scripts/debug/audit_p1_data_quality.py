#!/usr/bin/env python3
"""data_cache/market_data/ 全量质检 — 108 张注册表 for 审计 20260708.

Writes:
  data_cache/temp/research/audit_20260708/data_quality_report.csv
  data_cache/temp/research/audit_20260708/drifts_detail.jsonl
  data_cache/temp/research/audit_20260708/report.md
"""

from __future__ import annotations

import csv
import json
import os
import sys
import traceback
from datetime import datetime
from glob import glob

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_v2.schemas import get_table_schema, list_tables

OUT_DIR = "data_cache/temp/research/audit_20260708"
os.makedirs(OUT_DIR, exist_ok=True)

MARKET_DATA = "data_cache/market_data"

# ---------- helpers ----------

PYARROW_DTYPE_MAP = {
    "string": "string",
    "date": "date64",  # or date32, but we check both
    "int64": "int64",
    "float64": "double",
    "bool": "bool",
}


def _normalise_dtype(pa_type_str: str) -> str:
    t = str(pa_type_str).lower()
    if "date" in t:
        return "date"
    if "string" in t or "utf8" in t or "large_string" in t:
        return "string"
    if "double" in t or "float64" in t:
        return "double"
    if "int64" in t or "int32" in t:
        return "int64"
    return t


def _schema_dtype_to_pa(s: str) -> str:
    """Map schema type string to pyarrow type string for comparison."""
    m = {
        "string": "string",
        "date": "date",
        "int64": "int64",
        "float64": "double",
        "bool": "bool",
    }
    return m.get(s, s)


def _fmt_mb(size_bytes: int) -> float:
    return round(size_bytes / 1024 / 1024, 2)


def check_partitions(
    table_name: str, storage_layer: str, partition_by: str | None
) -> list[str]:
    """Return sorted list of partition paths under data_cache/market_data/{layer}/{name}/"""
    base = os.path.join(MARKET_DATA, storage_layer, table_name)
    if not os.path.isdir(base):
        return []
    if partition_by is None:
        # flat table, no partitions
        return sorted(glob(os.path.join(base, "*.parquet")))
    pattern = os.path.join(base, f"{partition_by}=*.parquet")
    files = sorted(glob(pattern))
    # also check sub-partitions like date=2025-01-01/symbol=*.parquet
    subdirs = sorted(glob(os.path.join(base, f"{partition_by}=*")))
    for d in subdirs:
        if os.path.isdir(d):
            files.extend(sorted(glob(os.path.join(d, "*.parquet"))))
    return sorted(set(files))


def get_all_columns(partition_files: list[str], max_read: int = 20) -> set[str]:
    """Union of all columns seen across up to max_read partitions."""
    cols: set[str] = set()
    for f in partition_files[:max_read]:
        try:
            s = pq.read_schema(f)
            cols.update(s.names)
        except Exception:
            pass
    return cols


def get_partition_column_count(
    partition_files: list[str], max_read: int = 20
) -> list[tuple[str, set[str]]]:
    """Return (file, set_of_columns) for each partition."""
    result = []
    for f in partition_files[:max_read]:
        try:
            s = pq.read_schema(f)
            result.append((os.path.basename(f), set(s.names)))
        except Exception:
            pass
    return result


def check_dtypes(schema_cols: dict[str, str], partition_files: list[str]) -> list[str]:
    """Return list of column names where dtype mismatches schema expectation."""
    issues = []
    for col, expected in schema_cols.items():
        found_dtypes = set()
        for f in partition_files[:20]:
            try:
                s = pq.read_schema(f)
                if col in s.names:
                    pa_t = str(s.field(col).type).lower()
                    found_dtypes.add(pa_t)
            except Exception:
                pass
        if found_dtypes:
            norm = _normalise_dtype(list(found_dtypes)[0])
            exp_pa = _schema_dtype_to_pa(expected)
            # date can be date32 or date64, both fine
            if norm == "date" and exp_pa == "date":
                continue
            if norm != exp_pa:
                issues.append(
                    f"{col}:expected={expected}/actual={','.join(found_dtypes)}"
                )
    return issues


def check_pk_duplicates(
    table_name: str, storage_layer: str, pk: list[str]
) -> tuple[float, str]:
    """Read one partition (the first) and check PK uniqueness.

    Returns (ratio, sample_info).
    """
    base = os.path.join(MARKET_DATA, storage_layer, table_name)
    if not os.path.isdir(base):
        return 0.0, ""
    files = sorted(glob(os.path.join(base, "*.parquet")))
    if not files:
        subdirs = sorted(glob(os.path.join(base, "date=*")))
        for d in subdirs:
            files.extend(sorted(glob(os.path.join(d, "*.parquet"))))
    for f in files:
        try:
            t = pq.read_table(f)
            if t.num_rows == 0 or not pk:
                continue
            # check pk cols exist
            pk_existing = [c for c in pk if c in t.column_names]
            if not pk_existing:
                continue
            n_total = t.num_rows
            n_unique_pk = t.select(pk_existing).combine_chunks().num_rows
            # simple dedup by selecting distinct -> use pyarrow compute
            import pyarrow.compute as pc

            # distinct rows by subset
            col_arrays = [t.column(c) for c in pk_existing]
            combined = pc.binary_join(
                col_arrays[0],
                col_arrays[1] if len(col_arrays) > 1 else col_arrays[0],
                "|",
            )
            for ca in col_arrays[2:]:
                combined = pc.binary_join(combined, ca, "|")
            distinct_count = len(pc.unique(combined))
            dup_ratio = (
                0.0 if distinct_count == 0 else round(1 - distinct_count / n_total, 6)
            )
            return dup_ratio, os.path.basename(f)
        except Exception:
            continue
    return 0.0, ""


def partition_col_in_file(
    schema_cols: dict[str, str], partition_by: str, files: list[str]
) -> bool:
    """Check if the partition column also appears as a regular column in parquet files."""
    for f in files[:10]:
        try:
            s = pq.read_schema(f)
            if partition_by in s.names:
                return True
            return False
        except Exception:
            continue
    return False


# ---------- main ----------

tables = list_tables()
N = len(tables)
rows = []
drifts: list[dict] = []

for idx, tname in enumerate(tables):
    if (idx + 1) % 10 == 0:
        print(f"Progress: {idx + 1}/{N}", file=sys.stderr)

    schema = get_table_schema(tname)
    if schema is None:
        rows.append(
            {
                "table": tname,
                "storage_layer": "unknown",
                "partitions": 0,
                "total_files": 0,
                "size_mb": 0.0,
                "schema_cols": "[]",
                "actual_cols": "[]",
                "missing_cols": "[]",
                "extra_cols": "[]",
                "dtype_issues": "[]",
                "pk_duplicate_ratio": 0.0,
                "partition_col_in_file": False,
                "first_bad_partition": "",
                "last_good_partition": "",
                "partition_consistency_score": 0,
                "health_score": 0,
                "health_status": "MISSING_SCHEMA",
                "error": "Table not found in registry",
            }
        )
        continue

    sl = schema.storage_layer
    pb = schema.partition_by
    pk = schema.primary_key
    s_cols = set(schema.schema.keys())
    health = 100

    # empty schemas
    expected = dict(schema.schema)  # preserve order

    # Find partitions
    files = check_partitions(tname, sl, pb)
    # Actually partitions = distinct partition values
    part_values = set()
    for f in files:
        # extract partition value from path
        parts = f.replace(MARKET_DATA + "/", "").split("/")
        for p in parts:
            if pb and p.startswith(f"{pb}="):
                part_values.add(p.split("=", 1)[1])
    partition_count = len(part_values) if pb else 1

    total_files = len(files)
    total_size = sum(os.path.getsize(f) for f in files)

    if total_files == 0:
        rows.append(
            {
                "table": tname,
                "storage_layer": sl,
                "partitions": 0,
                "total_files": 0,
                "size_mb": 0.0,
                "schema_cols": sorted(s_cols),
                "actual_cols": "[]",
                "missing_cols": sorted(s_cols),
                "extra_cols": "[]",
                "dtype_issues": "[]",
                "pk_duplicate_ratio": 0.0,
                "partition_col_in_file": False,
                "first_bad_partition": "",
                "last_good_partition": "",
                "partition_consistency_score": 0,
                "health_score": 0,
                "health_status": "NO_DATA",
                "error": "",
            }
        )
        continue

    try:
        actual_cols_all = get_all_columns(files, max_read=20)
        actual_cols = sorted(actual_cols_all)

        missing = sorted(s_cols - actual_cols_all)
        extra = sorted(actual_cols_all - s_cols)

        dtype_issues = check_dtypes(expected, files)

        # Partition consistency
        part_col_sets = get_partition_column_count(files, max_read=20)
        first_bad = ""
        last_good = ""
        if part_col_sets:
            reference = part_col_sets[0][1]
            first_bad_ts = ""
            last_good_ts = part_col_sets[0][0]
            for fname, cset in part_col_sets:
                if cset != reference:
                    if not first_bad_ts:
                        first_bad_ts = fname
                else:
                    last_good_ts = fname
            first_bad = first_bad_ts
            last_good = last_good_ts

        consistent_count = sum(1 for _, cset in part_col_sets if cset == reference)
        consistency_score = (
            round(consistent_count / max(len(part_col_sets), 1) * 100, 1)
            if part_col_sets
            else 0
        )

        # Partition col in file
        pcol_in_file = partition_col_in_file(expected, pb, files) if pb else False

        # PK duplicates
        dup_ratio, dup_sample = check_pk_duplicates(tname, sl, pk)

        # ---- health score ----
        health = 100
        if len(missing) > 0:
            health -= len(missing) * 5
        if len(extra) > 0:
            health -= len(extra) * 3
        if dtype_issues:
            health -= len(dtype_issues) * 5
        if dup_ratio > 0:
            health -= 15
        if not pcol_in_file:
            health -= 10
        # partition consistency penalty
        missing_cols_in_partition = 0
        for _, cset in part_col_sets:
            if cset != reference:
                missing_cols_in_partition += 1
                break
        if missing_cols_in_partition > 0:
            health -= 20
        health = max(0, health)

        # Status
        if health >= 80:
            status = "HEALTHY"
        elif health >= 50:
            status = "WARN"
        elif health > 0:
            status = "DEGRADED"
        else:
            status = "CRITICAL"

        row = {
            "table": tname,
            "storage_layer": sl,
            "partitions": partition_count,
            "total_files": total_files,
            "size_mb": _fmt_mb(total_size),
            "schema_cols": len(s_cols),
            "actual_cols": len(actual_cols),
            "missing_cols": json.dumps(missing, ensure_ascii=False),
            "extra_cols": json.dumps(extra, ensure_ascii=False),
            "dtype_issues": json.dumps(dtype_issues, ensure_ascii=False),
            "pk_duplicate_ratio": dup_ratio,
            "partition_col_in_file": pcol_in_file,
            "first_bad_partition": first_bad,
            "last_good_partition": last_good,
            "partition_consistency_score": consistency_score,
            "health_score": health,
            "health_status": status,
            "error": "",
        }
        rows.append(row)

        # Record drifts
        drift_entry = {
            "table": tname,
            "storage_layer": sl,
            "schema_cols": sorted(s_cols),
            "actual_cols": actual_cols,
            "missing_cols": missing,
            "extra_cols": extra,
            "dtype_issues": dtype_issues,
            "dup_ratio": dup_ratio,
            "consistency_score": consistency_score,
            "health_score": health,
            "timestamp": datetime.now().isoformat(),
        }
        drifts.append(drift_entry)

    except Exception as e:
        tb = traceback.format_exc()
        rows.append(
            {
                "table": tname,
                "storage_layer": sl,
                "partitions": partition_count if "partition_count" in dir() else 0,
                "total_files": total_files if "total_files" in dir() else 0,
                "size_mb": _fmt_mb(total_size) if "total_size" in dir() else 0.0,
                "schema_cols": len(s_cols),
                "actual_cols": "[]",
                "missing_cols": "[]",
                "extra_cols": "[]",
                "dtype_issues": "[]",
                "pk_duplicate_ratio": 0.0,
                "partition_col_in_file": False,
                "first_bad_partition": "",
                "last_good_partition": "",
                "partition_consistency_score": 0,
                "health_score": 0,
                "health_status": "ERROR",
                "error": str(e)[:500],
            }
        )
        drifts.append(
            {
                "table": tname,
                "error": str(e),
                "traceback": tb,
                "timestamp": datetime.now().isoformat(),
            }
        )

print(f"Progress: {N}/{N}", file=sys.stderr)

# ---------- write CSV ----------
csv_path = os.path.join(OUT_DIR, "data_quality_report.csv")
fieldnames = [
    "table",
    "storage_layer",
    "partitions",
    "total_files",
    "size_mb",
    "schema_cols",
    "actual_cols",
    "missing_cols",
    "extra_cols",
    "dtype_issues",
    "pk_duplicate_ratio",
    "partition_col_in_file",
    "first_bad_partition",
    "last_good_partition",
    "partition_consistency_score",
    "health_score",
    "health_status",
    "error",
]
with open(csv_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(rows)

# ---------- write JSONL ----------
jsonl_path = os.path.join(OUT_DIR, "drifts_detail.jsonl")
with open(jsonl_path, "w") as f:
    f.writelines(json.dumps(d, ensure_ascii=False, default=str) + "\n" for d in drifts)

# ---------- write report.md ----------
report_lines = []
report_lines.append("# 数据全景质量检查报告 — 2026-07-08\n")
report_lines.append(f"> 生成时间: {datetime.now().isoformat()}\n")
report_lines.append("---\n")

# 1. Overview
total = len(rows)
exists = sum(1 for r in rows if r["total_files"] > 0)
healthy = sum(1 for r in rows if r["health_status"] == "HEALTHY")
warn = sum(1 for r in rows if r["health_status"] == "WARN")
degraded = sum(1 for r in rows if r["health_status"] == "DEGRADED")
critical = sum(1 for r in rows if r["health_status"] == "CRITICAL")
no_data = sum(1 for r in rows if r["health_status"] == "NO_DATA")
error = sum(1 for r in rows if r["health_status"] == "ERROR")
missing_schema = sum(1 for r in rows if r["health_status"] == "MISSING_SCHEMA")

total_size_mb = sum(
    r["size_mb"] for r in rows if isinstance(r["size_mb"], (int, float))
)
total_files = sum(r["total_files"] for r in rows if isinstance(r["total_files"], int))
total_partitions = sum(
    r["partitions"] for r in rows if isinstance(r["partitions"], int)
)

report_lines.append("## 1. 总览统计\n")
report_lines.append("| 指标 | 数值 |\n|---|---|\n")
report_lines.append(f"| 注册表总数 | {total} |\n")
report_lines.append(f"| 存在数据(>0文件) | {exists} |\n")
report_lines.append(f"| 无数据(0文件) | {no_data} |\n")
report_lines.append(f"| 读取出错 | {error} |\n")
report_lines.append(f"| Schema未注册 | {missing_schema} |\n")
report_lines.append(f"| 总数据量 | {_fmt_mb(total_size_mb)} MB |\n")
report_lines.append(f"| 总分区数 | {total_partitions} |\n")
report_lines.append(f"| 总文件数 | {total_files} |\n")
report_lines.append("\n### 健康分布\n")
report_lines.append("| 状态 | 数量 |\n|---|---|\n")
report_lines.append(f"| HEALTHY(≥80) | {healthy} |\n")
report_lines.append(f"| WARN(50-79) | {warn} |\n")
report_lines.append(f"| DEGRADED(1-49) | {degraded} |\n")
report_lines.append(f"| CRITICAL(0) | {critical} |\n")
report_lines.append(f"| NO_DATA | {no_data} |\n")
report_lines.append(f"| ERROR | {error} |\n")
report_lines.append(f"| MISSING_SCHEMA | {missing_schema} |\n")
report_lines.append("\n---\n")

# 2. By storage layer
report_lines.append("## 2. 按存储层分组统计\n")
layers = sorted(set(r["storage_layer"] for r in rows))
report_lines.append(
    "| Layer | 总数 | 有数据 | HEALTHY | WARN | DEGRADED | CRITICAL | NO_DATA | ERROR | 总MB |\n|---|---|---|---|---|---|---|---|---|---|\n"
)
for layer in layers:
    lrows = [r for r in rows if r["storage_layer"] == layer]
    ltot = len(lrows)
    ldata = sum(1 for r in lrows if r["total_files"] > 0)
    lh = sum(1 for r in lrows if r["health_status"] == "HEALTHY")
    lw = sum(1 for r in lrows if r["health_status"] == "WARN")
    ld = sum(1 for r in lrows if r["health_status"] == "DEGRADED")
    lc = sum(1 for r in lrows if r["health_status"] == "CRITICAL")
    ln = sum(1 for r in lrows if r["health_status"] == "NO_DATA")
    le = sum(1 for r in lrows if r["health_status"] == "ERROR")
    ls = sum(r["size_mb"] for r in lrows if isinstance(r["size_mb"], (int, float)))
    report_lines.append(
        f"| {layer} | {ltot} | {ldata} | {lh} | {lw} | {ld} | {lc} | {ln} | {le} | {_fmt_mb(ls)} |\n"
    )
report_lines.append("\n---\n")

# 3. Priority fix list (worst 20)
report_lines.append("## 3. 优先修复清单 (Health Score 升序 Top 20)\n")
report_lines.append(
    "| # | Table | Layer | Health | Status | 缺列 | 多列 | dtype问题 | PK重复 | 分区一致 | 文件数 |\n|---|---|---|---|---|---|---|---|---|---|---|\n"
)
sorted_rows = sorted(rows, key=lambda r: (r["health_score"], -r["total_files"]))
for i, r in enumerate(sorted_rows[:20], 1):
    missing = (
        json.loads(r["missing_cols"])
        if isinstance(r["missing_cols"], str)
        else r.get("missing_cols", [])
    )
    extra = (
        json.loads(r["extra_cols"])
        if isinstance(r["extra_cols"], str)
        else r.get("extra_cols", [])
    )
    dtype = (
        json.loads(r["dtype_issues"])
        if isinstance(r["dtype_issues"], str)
        else r.get("dtype_issues", [])
    )
    report_lines.append(
        f"| {i} | {r['table']} | {r['storage_layer']} | {r['health_score']} | {r['health_status']} "
        f"| {len(missing)} | {len(extra)} | {len(dtype)} "
        f"| {r['pk_duplicate_ratio']} | {r['partition_consistency_score']} | {r['total_files']} |\n"
    )
report_lines.append("\n---\n")

# 3b. All tables with issues (non-healthy)
non_healthy = [
    r for r in rows if r["health_status"] not in ("HEALTHY", "MISSING_SCHEMA")
]
report_lines.append("## 3b. 完整问题清单 (非 HEALTHY 表)\n\n")
for r in non_healthy:
    missing = (
        json.loads(r["missing_cols"])
        if isinstance(r["missing_cols"], str)
        else r.get("missing_cols", [])
    )
    extra = (
        json.loads(r["extra_cols"])
        if isinstance(r["extra_cols"], str)
        else r.get("extra_cols", [])
    )
    dtype = (
        json.loads(r["dtype_issues"])
        if isinstance(r["dtype_issues"], str)
        else r.get("dtype_issues", [])
    )
    error_info = f" error={r['error']}" if r["error"] else ""
    report_lines.append(
        f"- **{r['table']}** ({r['storage_layer']}): health={r['health_score']}/{r['health_status']}"
        f", 缺列={missing}, 多列={extra}, dtype={dtype}"
        f", PK重复={r['pk_duplicate_ratio']}, 分区一致={r['partition_consistency_score']}"
        f"{error_info}\n"
    )
report_lines.append("\n---\n")

# 4. Drift detail file
report_lines.append("## 4. 漂移详情\n")
report_lines.append(
    f"详细列结构漂移、dtype差异、主键重复等记录在 `drifts_detail.jsonl` ({len(drifts)} 条记录)\n"
)
report_lines.append("\n---\n")

# 5. Tables with no data / error
report_lines.append("## 5. 无数据 / 未注册 / 错误表\n\n")
no_data_tables = [
    r for r in rows if r["total_files"] == 0 and r["health_status"] != "MISSING_SCHEMA"
]
if no_data_tables:
    report_lines.append("### 无数据表 (0 file)\n")
    for r in no_data_tables:
        report_lines.append(f"- {r['table']} ({r['storage_layer']})\n")
    report_lines.append("\n")

error_tables = [
    r
    for r in rows
    if r["error"] and r["health_status"] not in ("NO_DATA", "MISSING_SCHEMA")
]
if error_tables:
    report_lines.append("### 读取出错表\n")
    for r in error_tables:
        report_lines.append(f"- {r['table']} ({r['storage_layer']}): {r['error']}\n")
    report_lines.append("\n")

with open(os.path.join(OUT_DIR, "report.md"), "w") as f:
    f.writelines(report_lines)

print("\nOutput files:")
print(f"  {csv_path} — {len(rows)} rows")
print(f"  {jsonl_path} — {len(drifts)} lines")
print(f"  {os.path.join(OUT_DIR, 'report.md')} — {len(report_lines)} lines")
