"""数据全景质量检查阶段 1 — 全分区扫描

输出:
  data_cache/temp/research/audit_20260708/data_quality_report.csv
  data_cache/temp/research/audit_20260708/drifts_detail.jsonl
  data_cache/temp/research/audit_20260708/report.md
  data_cache/temp/research/audit_20260708/scan_progress.log
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
import traceback

import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.schemas import TABLES

MARKET_DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data"
OUTPUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "research" / "audit_20260708"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = OUTPUT_DIR / "scan_progress.log"
CSV_FILE = OUTPUT_DIR / "data_quality_report.csv"
DRIFTS_FILE = OUTPUT_DIR / "drifts_detail.jsonl"
REPORT_FILE = OUTPUT_DIR / "report.md"

# Load schemas for dtype mapping
SCHEMA_DTYPE_MAP = {
    "string": "large_string",
    "date": "timestamp[us]",
    "float64": "double",
    "int64": "int64",
    "bool": "bool",
}


def log(msg: str) -> None:
    with open(LOG_FILE, "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


def _get_partition_col(table_name: str) -> str:
    t = TABLES.get_or_none(table_name)
    if t is None or t.partition_by is None:
        return "date"
    return t.partition_by


def list_partitions(storage_layer: str, table_name: str) -> list[str]:
    base = MARKET_DATA_DIR / storage_layer / table_name
    if not base.exists():
        return []
    parts = []
    for entry in sorted(base.iterdir()):
        if entry.is_dir() and "=" in entry.name:
            parts.append(entry.name.split("=", 1)[1])
    return parts


def read_parquet_schema(file_path: pathlib.Path) -> pq.ParquetFile | None:
    try:
        return pq.ParquetFile(file_path)
    except Exception:
        return None


def col_set_from_schema(pf: pq.ParquetFile) -> set[str]:
    return {str(f.name) for f in pf.schema_arrow}


def dtypes_from_schema(pf: pq.ParquetFile) -> dict[str, str]:
    return {str(f.name): str(f.type) for f in pf.schema_arrow}


def estimate_size(storage_layer: str, table_name: str) -> tuple[int, float]:
    base = MARKET_DATA_DIR / storage_layer / table_name
    if not base.exists():
        return 0, 0.0
    total = 0
    files = 0
    for f in base.rglob("*.parquet"):
        if f.is_file():
            total += f.stat().st_size
            files += 1
    return files, round(total / (1024 * 1024), 2)


PYARROW_TO_PD = {
    "large_string": "string",
    "string": "string",
    "double": "float64",
    "float": "float64",
    "int64": "int64",
    "int32": "int64",
    "bool": "bool",
    "timestamp[us]": "date",
    "timestamp[ms]": "date",
    "date32[day]": "date",
    "date64[ms]": "date",
}


def dtype_label(arrow_type: str) -> str:
    """Normalize parquet/arrow type to schema canonical label."""
    return PYARROW_TO_PD.get(arrow_type, arrow_type)


def check_single_table(table_name: str) -> dict:
    """Fully scan one table following the spec."""
    result: dict = {
        "table": table_name,
        "storage_layer": "",
        "partitions": 0,
        "total_files": 0,
        "size_mb": 0.0,
        "schema_cols": 0,
        "actual_cols_unique": 0,
        "missing_cols": "",
        "extra_cols": "",
        "dtype_issues": "",
        "pk_duplicate_ratio": "",
        "partition_col_in_file": "",
        "first_bad_partition": "",
        "last_good_partition": "",
        "partition_consistency_score": "",
        "health_score": 0,
        "health_status": "MISSING",
        "sample_rows": "",
        "error": "",
    }

    schema_def = TABLES.get_or_none(table_name)
    if schema_def is None:
        result["error"] = "not_registered"
        return result

    storage_layer = schema_def.storage_layer
    result["storage_layer"] = storage_layer
    expected_schema = dict(schema_def.schema)
    expected_names = set(expected_schema.keys())
    pk = schema_def.primary_key
    pk_list = [pk] if isinstance(pk, str) else list(pk or [])
    partition_col = schema_def.partition_by

    base = MARKET_DATA_DIR / storage_layer / table_name

    # Handle theme_meta / theme_stock (partition_by=None)
    if partition_col is None:
        # These are flat directories with parquet files
        try:
            files = list(base.glob("*.parquet"))
        except Exception:
            files = []
        if not files:
            result["error"] = "no_files_found"
            return result
        total_files, size_mb = estimate_size(storage_layer, table_name)
        result["total_files"] = total_files
        result["size_mb"] = size_mb
        result["partitions"] = 1  # flat dir counted as 1 partition

        pf = read_parquet_schema(files[0])
        if pf is None:
            result["error"] = "cannot_read_parquet_metadata"
            return result

        actual_cols = col_set_from_schema(pf)
        actual_dtypes = dtypes_from_schema(pf)
        result["schema_cols"] = len(expected_names)
        result["actual_cols_unique"] = len(actual_cols)
        missing = expected_names - actual_cols
        extra = actual_cols - expected_names
        result["missing_cols"] = ",".join(sorted(missing))
        result["extra_cols"] = ",".join(sorted(extra))
        result["partition_col_in_file"] = "N/A (no partition)"

        dtype_issues_list = []
        for col, expected_type in expected_schema.items():
            if col in actual_dtypes:
                actual = actual_dtypes[col]
                expected_pa = SCHEMA_DTYPE_MAP.get(expected_type, expected_type)
                if _dtype_mismatch(expected_pa, actual):
                    dtype_issues_list.append(
                        f"{col}:{expected_type}:{dtype_label(actual)}"
                    )
        if dtype_issues_list:
            result["dtype_issues"] = "|".join(dtype_issues_list)

        # PK check
        try:
            df = pd.read_parquet(files[0])
            result["sample_rows"] = str(len(df))
            if pk_list:
                present = [c for c in pk_list if c in df.columns]
                if present:
                    dup = int(df.duplicated(subset=present).sum())
                    ratio = round(dup / len(df), 4) if len(df) > 0 else 0
                    result["pk_duplicate_ratio"] = str(ratio)
        except Exception as e:
            result["error"] = f"pk_scan_fail:{e}"

        result["partition_consistency_score"] = "100"
        # Score
        score = _calc_health_score(
            exists=True,
            missing_cols=missing,
            extra_cols=extra,
            dtype_issues=dtype_issues_list,
            pk_dup=result.get("pk_duplicate_ratio", ""),
            partition_col_in_file=True,
            partition_consistent=True,
        )
        result["health_score"] = score
        result["health_status"] = _health_label(score)
        return result

    # Standard partitioned table
    parts = list_partitions(storage_layer, table_name)
    if not parts:
        result["error"] = "no_partitions_found"
        return result

    total_files, size_mb = estimate_size(storage_layer, table_name)
    result["total_files"] = total_files
    result["size_mb"] = size_mb
    result["partitions"] = len(parts)

    # Scan partitions: for financial_* series scan all; others scan first 20 + last 20
    is_financial = table_name.startswith("financial_")
    sample_indices: list[int] = []
    n = len(parts)
    if is_financial:
        sample_indices = list(range(n))
    elif n <= 40:
        sample_indices = list(range(n))
    else:
        sample_indices = list(range(20)) + list(range(n - 20, n))

    # Read schemas across sampled partitions
    partition_col_sets: dict[str, set[str]] = {}
    partition_dtype_maps: dict[str, dict[str, str]] = {}
    last_partition_val = parts[-1]

    for idx in sample_indices:
        pval = parts[idx]
        part_dir = base / f"{partition_col}={pval}"
        if not part_dir.exists():
            # try common alternatives
            for alt_col in (
                "date",
                "report_date",
                "announce_date",
                "release_date",
                "survey_date",
                "ex_date",
                "effective_date",
                "fetch_date",
                "pub_date",
                "trade_date",
                "disclosure_date",
                "q_date",
            ):
                alt = base / f"{alt_col}={pval}"
                if alt.exists():
                    part_dir = alt
                    break
        if not part_dir.exists():
            continue
        parquet_files = list(part_dir.glob("*.parquet"))
        if not parquet_files:
            continue
        pf = read_parquet_schema(parquet_files[0])
        if pf is None:
            continue
        partition_col_sets[pval] = col_set_from_schema(pf)
        partition_dtype_maps[pval] = dtypes_from_schema(pf)

        # Sample rows for first partition only
        if idx == 0:
            try:
                df = pd.read_parquet(parquet_files[0])
                result["sample_rows"] = str(len(df))
            except Exception:
                pass

    if not partition_col_sets:
        result["error"] = "cannot_read_any_partition_metadata"
        return result

    # Determine reference column set (from latest partition)
    reference_cols = partition_col_sets.get(last_partition_val, set())
    reference_dtypes = partition_dtype_maps.get(last_partition_val, {})
    if not reference_cols:
        # fallback: any partition
        reference_cols = next(iter(partition_col_sets.values()))
        reference_dtypes = next(iter(partition_dtype_maps.values()))

    result["schema_cols"] = len(expected_names)
    result["actual_cols_unique"] = len(reference_cols)

    missing = expected_names - reference_cols
    extra = reference_cols - expected_names
    result["missing_cols"] = ",".join(sorted(missing))
    result["extra_cols"] = ",".join(sorted(extra))

    # Partition col in file?
    part_col_in_file = str(partition_col) in reference_cols
    result["partition_col_in_file"] = str(part_col_in_file)

    # Dtype issues against expected schema (only on latest partition)
    dtype_issues_list = []
    for col, expected_type in expected_schema.items():
        if col in reference_dtypes:
            actual = reference_dtypes[col]
            expected_pa = SCHEMA_DTYPE_MAP.get(expected_type, expected_type)
            if _dtype_mismatch(expected_pa, actual):
                dtype_issues_list.append(f"{col}:{expected_type}:{dtype_label(actual)}")
    if dtype_issues_list:
        result["dtype_issues"] = "|".join(dtype_issues_list)

    # Partition consistency: compare all sampled partitions to latest
    inconsistent_partitions = []
    first_bad = ""
    last_good = ""

    for pval, colset in partition_col_sets.items():
        if colset != reference_cols:
            inconsistent_partitions.append(pval)
            if not first_bad:
                first_bad = pval

    # Find last good partition (highest value with consistent cols)
    for pval in reversed(sorted(partition_col_sets.keys())):
        if partition_col_sets[pval] == reference_cols:
            last_good = pval
            break

    result["first_bad_partition"] = first_bad
    result["last_good_partition"] = last_good

    total_sampled = len(partition_col_sets)
    bad_count = len(inconsistent_partitions)
    consistency_score = (
        round((1 - bad_count / total_sampled) * 100, 1) if total_sampled > 0 else 100
    )
    result["partition_consistency_score"] = str(consistency_score)

    # PK duplicate check (first partition, actual data read)
    pk_dup_ratio = ""
    if partition_col_sets:
        first_pval = parts[sample_indices[0]]
        first_dir = base / f"{partition_col}={first_pval}"
        if not first_dir.exists():
            for alt_col in (
                "date",
                "report_date",
                "announce_date",
                "release_date",
                "survey_date",
                "ex_date",
                "effective_date",
                "fetch_date",
                "pub_date",
                "trade_date",
                "disclosure_date",
                "q_date",
            ):
                alt = base / f"{alt_col}={first_pval}"
                if alt.exists():
                    first_dir = alt
                    break
        first_files = list(first_dir.glob("*.parquet"))
        if first_files and pk_list:
            try:
                df_sample = pd.read_parquet(first_files[0])
                present = [c for c in pk_list if c in df_sample.columns]
                if present:
                    dup = int(df_sample.duplicated(subset=present).sum())
                    ratio = round(dup / len(df_sample), 4) if len(df_sample) > 0 else 0
                    pk_dup_ratio = str(ratio)
            except Exception as e:
                result["error"] = f"pk_scan_fail:{e}"
    result["pk_duplicate_ratio"] = pk_dup_ratio

    # Score
    pk_dup_val = float(pk_dup_ratio) if pk_dup_ratio else 0.0
    is_consistent = bad_count == 0
    score = _calc_health_score(
        exists=True,
        missing_cols=missing,
        extra_cols=extra,
        dtype_issues=dtype_issues_list,
        pk_dup=pk_dup_val,
        partition_col_in_file=part_col_in_file,
        partition_consistent=is_consistent,
    )
    result["health_score"] = score
    result["health_status"] = _health_label(score)

    # Write drifts detail
    for pval in inconsistent_partitions:
        drift = {
            "table": table_name,
            "partition": pval,
            "partition_col": partition_col,
            "expected_cols": sorted(reference_cols),
            "actual_cols": sorted(partition_col_sets.get(pval, set())),
            "missing_in_partition": sorted(
                reference_cols - partition_col_sets.get(pval, set())
            ),
            "extra_in_partition": sorted(
                partition_col_sets.get(pval, set()) - reference_cols
            ),
        }
        with open(DRIFTS_FILE, "a") as f:
            f.write(json.dumps(drift, ensure_ascii=False) + "\n")

    return result


def _dtype_mismatch(expected: str, actual: str) -> bool:
    """Check if actual parquet dtype mismatches expected schema dtype.

    Both `expected` (canonical schema dtype name) and `actual` (raw arrow type
    string) are normalized through PYARROW_TO_PD before comparison, so equivalent
    types (string/large_string, date/timestamp/date32, etc.) match.
    """
    expected_normalized = PYARROW_TO_PD.get(expected, expected)
    actual_normalized = PYARROW_TO_PD.get(actual, actual)
    return expected_normalized != actual_normalized


def _calc_health_score(
    exists: bool,
    missing_cols: set,
    extra_cols: set,
    dtype_issues: list,
    pk_dup: float | str,
    partition_col_in_file: bool,
    partition_consistent: bool,
) -> int:
    if not exists:
        return 0
    score = 100

    n_missing = len(missing_cols)
    if n_missing:
        score -= min(n_missing * 5, 30)

    n_extra = len(extra_cols)
    if n_extra:
        score -= min(n_extra * 3, 15)

    n_dtype = len(dtype_issues)
    if n_dtype:
        score -= min(n_dtype * 5, 25)

    if isinstance(pk_dup, str):
        pk_dup_val = float(pk_dup) if pk_dup else 0.0
    else:
        pk_dup_val = pk_dup
    if pk_dup_val > 0:
        score -= 15

    if not partition_col_in_file:
        score -= 10

    if not partition_consistent:
        score -= 20

    return max(score, 0)


def _health_label(score: int) -> str:
    if score >= 80:
        return "OK"
    if score >= 50:
        return "WARN"
    if score > 0:
        return "BAD"
    return "MISSING"


def main():
    all_tables = sorted(TABLES.list_all().keys())
    total = len(all_tables)
    log(f"Starting scan: {total} tables")
    log("─" * 60)

    results = []
    errors = []
    start_time = time.time()

    for i, name in enumerate(all_tables):
        try:
            r = check_single_table(name)
            results.append(r)
        except Exception as e:
            tb = traceback.format_exc()
            log(f"[{i + 1}/{total}] ERROR {name}: {e}")
            errors.append({"table": name, "error": str(e)})
            results.append(
                {
                    "table": name,
                    "storage_layer": "",
                    "partitions": 0,
                    "total_files": 0,
                    "size_mb": 0.0,
                    "schema_cols": 0,
                    "actual_cols_unique": 0,
                    "missing_cols": "",
                    "extra_cols": "",
                    "dtype_issues": "",
                    "pk_duplicate_ratio": "",
                    "partition_col_in_file": "",
                    "first_bad_partition": "",
                    "last_good_partition": "",
                    "partition_consistency_score": "",
                    "health_score": 0,
                    "health_status": "MISSING",
                    "sample_rows": "",
                    "error": str(e),
                }
            )

        score = results[-1].get("health_score", 0)
        if (i + 1) % 10 == 0:
            log(f"[{i + 1}/{total}] done {name} score={score}")

    elapsed = time.time() - start_time

    # Write CSV
    df = pd.DataFrame(results)
    csv_cols = [
        "table",
        "storage_layer",
        "partitions",
        "total_files",
        "size_mb",
        "schema_cols",
        "actual_cols_unique",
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
        "sample_rows",
        "error",
    ]
    df[csv_cols].to_csv(CSV_FILE, index=False)
    log(f"CSV written: {len(results)} rows")

    # Write report
    summary_line = (
        f"Total tables: {total}, elapsed: {elapsed:.1f}s, errors: {len(errors)}"
    )
    log(summary_line)

    status_counts = {"OK": 0, "WARN": 0, "BAD": 0, "MISSING": 0}
    for r in results:
        status_counts[r.get("health_status", "MISSING")] = (
            status_counts.get(r.get("health_status", "MISSING"), 0) + 1
        )

    exists_count = sum(
        1
        for r in results
        if r.get("error")
        not in ("no_partitions_found", "no_files_found", "not_registered")
        and r.get("health_status") != "MISSING"
    )
    not_exists_count = total - exists_count

    # Layer stats
    from collections import Counter

    layer_status = {}
    for r in results:
        layer = r.get("storage_layer", "unknown")
        if layer not in layer_status:
            layer_status[layer] = Counter()
        hs = r.get("health_status", "MISSING")
        if r.get("error"):
            hs = "MISSING"
        layer_status[layer][hs] += 1

    # Top 15 worst
    sorted_by_score = sorted(results, key=lambda x: x.get("health_score", 0))
    worst_15 = [r for r in sorted_by_score if r.get("health_score", 0) > 0][:15]

    # Missing tables
    missing_tables = [
        r
        for r in results
        if r.get("error") in ("no_partitions_found", "no_files_found")
        or (not r.get("error") and r.get("health_status") == "MISSING")
    ]
    not_found_tables = [r for r in results if r.get("error") == "not_registered"]

    # Dtype inconsistency summary
    all_dtype_issues = []
    for r in results:
        di = r.get("dtype_issues", "")
        if di:
            for item in di.split("|"):
                if ":" in item:
                    all_dtype_issues.append(item)

    dtype_counter = Counter()
    for item in all_dtype_issues:
        parts = item.split(":")
        if len(parts) == 3:
            dtype_counter[f"{parts[1]}→{parts[2]}"] += 1

    lines = []
    lines.append("# 数据全景质量检查报告 (阶段1)")
    lines.append(f"\n- **检查时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- **总表数**: {total}")
    lines.append(f"- **检查耗时**: {elapsed:.1f}s")
    lines.append(f"- **错误**: {len(errors)}")
    lines.append("")

    lines.append("## 顶层统计")
    lines.append("| 指标 | 值 |")
    lines.append("|---|---|")
    lines.append(f"| 总注册表数 | {total} |")
    lines.append(f"| 存在数据 | {exists_count} |")
    lines.append(f"| 无数据 | {not_exists_count} |")
    lines.append(f"| 健康 (OK, ≥80) | {status_counts.get('OK', 0)} |")
    lines.append(f"| 警告 (WARN, 50-79) | {status_counts.get('WARN', 0)} |")
    lines.append(f"| 异常 (BAD, 1-49) | {status_counts.get('BAD', 0)} |")
    lines.append(f"| 缺失 (MISSING, 0) | {status_counts.get('MISSING', 0)} |")
    lines.append("")

    lines.append("## 按存储层分组统计")
    lines.append("| 存储层 | 总数 | OK | WARN | BAD | MISSING |")
    lines.append("|---|---|---|---|---|---|")
    for layer in sorted(layer_status.keys()):
        c = layer_status[layer]
        total_layer = sum(c.values())
        lines.append(
            f"| {layer} | {total_layer} | {c.get('OK', 0)} | {c.get('WARN', 0)} | {c.get('BAD', 0)} | {c.get('MISSING', 0)} |"
        )
    lines.append("")

    lines.append("## 评分最差的 15 张表")
    lines.append("| 排名 | 表名 | 存储层 | 评分 | 状态 | 问题摘要 |")
    lines.append("|---|---|---|---|---|---|")
    for rank, r in enumerate(worst_15, 1):
        issues = []
        mc = r.get("missing_cols", "")
        ec = r.get("extra_cols", "")
        di = r.get("dtype_issues", "")
        pk = r.get("pk_duplicate_ratio", "")
        pif = r.get("partition_col_in_file", "")
        pcs = r.get("partition_consistency_score", "")
        if mc:
            issues.append(f"缺{mc.count(',') + 1}列")
        if ec:
            issues.append(f"多{ec.count(',') + 1}列")
        if di:
            issues.append(f"dtype({di.count('|') + 1}处)")
        if pk and float(pk) > 0:
            issues.append(f"PK重复{pk}")
        if pif == "False":
            issues.append("分区列在文件内")
        if pcs and float(pcs) < 100:
            issues.append(f"分区不一致({pcs}%)")
        lines.append(
            f"| {rank} | {r['table']} | {r.get('storage_layer', '')} | {r.get('health_score', 0)} | {r.get('health_status', '')} | {'; '.join(issues)} |"
        )
    lines.append("")

    if missing_tables:
        lines.append("## 不存在数据的表")
        lines.append("| 表名 | 存储层 | 错误 |")
        lines.append("|---|---|---|")
        for r in missing_tables:
            err = r.get("error", "no_data")
            lines.append(f"| {r['table']} | {r.get('storage_layer', '')} | {err} |")
        lines.append("")

    if not_found_tables:
        lines.append("## 未注册的表（注册表中有但 schema 找不到）")
        for r in not_found_tables:
            lines.append(f"- {r['table']}: {r['error']}")
        lines.append("")

    if dtype_counter:
        lines.append("## dtype 不一致汇总")
        lines.append("| 期望→实际 | 出现次数 |")
        lines.append("|---|---|")
        for pattern, cnt in dtype_counter.most_common():
            lines.append(f"| {pattern} | {cnt} |")
        lines.append("")

    lines.append("## 数据完整性总结")
    lines.append("")
    lines.append(f"- **总数据量**: {sum(r.get('size_mb', 0) for r in results):.0f} MB")
    lines.append(f"- **总分区分量**: {sum(r.get('partitions', 0) for r in results):,}")
    lines.append(f"- **总文件数**: {sum(r.get('total_files', 0) for r in results):,}")
    lines.append(
        f"- **待处理问题表**: {status_counts.get('WARN', 0) + status_counts.get('BAD', 0)} 张"
    )
    lines.append("")

    with open(REPORT_FILE, "w") as f:
        f.writelines(line + "\n" for line in lines)

    log(f"Report written: {REPORT_FILE}")
    log("Done.")
    print(f"CSV: {CSV_FILE}")
    print(f"Report: {REPORT_FILE}")
    print(f"Drifts: {DRIFTS_FILE}")
    return results


if __name__ == "__main__":
    results = main()
