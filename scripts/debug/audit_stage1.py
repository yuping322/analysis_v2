"""Stage 1 全景数据质量盘点。

对所有注册表执行 schema/分区/主键一致性检查，输出
data_quality_report.csv + drifts_detail.jsonl + report.md。
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

try:
    import duckdb
except Exception:  # pragma: no cover
    duckdb = None

from analysis_v2.schemas import TABLES, list_tables

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
OUT_DIR = ROOT / "data_cache" / "temp" / "research" / "audit_20260708"
MARKET_DATA = ROOT / "data_cache" / "market_data"

CSV_PATH = OUT_DIR / "data_quality_report.csv"
JSONL_PATH = OUT_DIR / "drifts_detail.jsonl"
REPORT_PATH = OUT_DIR / "report.md"

# schema 中定义的字段类型映射 → 简化为可比较的形式
PA_TYPE_TO_STR = {
    "string": "string",
    "utf8": "string",
    "int32": "int",
    "int64": "int",
    "int16": "int",
    "int8": "int",
    "uint8": "int",
    "uint16": "int",
    "uint32": "int",
    "uint64": "int",
    "float32": "float",
    "float64": "float",
    "double": "float",
    "float": "float",
    "bool": "bool",
    "boolean": "bool",
    "date32": "date",
    "date64": "date",
    "timestamp[ms]": "datetime",
    "timestamp[us]": "datetime",
    "timestamp[s]": "datetime",
    "timestamp[ns]": "datetime",
}


def normalize_dtype(t: object) -> str:
    """将 pyarrow 或 schema 字符串类型归一化。"""
    s = str(t).lower()
    if s.startswith("date32") or s.startswith("date64"):
        return "date"
    if s.startswith("timestamp"):
        return "datetime"
    if s.startswith("decimal"):
        return "float"
    if "int" in s and "uint" not in s:
        return "int"
    if "uint" in s:
        return "int"
    if s in ("float", "float32", "float64", "double"):
        return "float"
    if s in ("bool", "boolean"):
        return "bool"
    if s in ("string", "utf8", "str", "large_string"):
        return "string"
    return s


def schema_dtype_normalize(t: str) -> str:
    s = str(t).lower().strip()
    mapping = {
        "string": "string",
        "str": "string",
        "utf8": "string",
        "int": "int",
        "int32": "int",
        "int64": "int",
        "integer": "int",
        "long": "int",
        "float": "float",
        "float32": "float",
        "float64": "float",
        "double": "float",
        "bool": "bool",
        "boolean": "bool",
        "date": "date",
        "datetime": "datetime",
        "timestamp": "datetime",
    }
    return mapping.get(s, s)


def table_dir(table) -> Path:
    return MARKET_DATA / table.storage_layer / table.name


def is_hive_partition_dir(name: str) -> bool:
    return "=" in name


def collect_partitions(root: Path) -> list[str]:
    """返回实际存在的分区目录列表（hadoop hive 风格 dir 名）。"""
    if not root.is_dir():
        return []
    out = []
    try:
        for e in sorted(os.listdir(root)):
            if e.startswith(".") or e.startswith("_") or e.startswith("_lock"):
                continue
            fp = root / e
            if not fp.is_dir():
                continue
            # 分区目录形如 "date=2013-01-04"
            if "=" in e or e == "data":
                out.append(e)
            else:
                # 非 hive 风格的子目录也作为分区
                out.append(e)
    except OSError:
        return []
    return out


def list_parquet_files(part_dir: Path) -> list[Path]:
    out = []
    try:
        for f in os.listdir(part_dir):
            if f.endswith(".parquet") or f.endswith(".parq"):
                out.append(part_dir / f)
    except OSError:
        return []
    return sorted(out)


def dir_size_mb(root: Path) -> float:
    total = 0
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                pass
    return round(total / 1024 / 1024, 2)


def safe_read_schema(path: Path):
    try:
        return pq.read_schema(str(path))
    except Exception:
        return None


def compute_health(score: int) -> str:
    if score >= 85:
        return "OK"
    if score >= 60:
        return "WARN"
    return "BAD"


def check_table(name: str, table) -> dict:
    """对单表执行所有检查。返回 record dict。"""
    rec: dict = {
        "table": name,
        "storage_layer": table.storage_layer,
        "partitions": 0,
        "total_files": 0,
        "size_mb": 0.0,
        "schema_cols": len(table.schema),
        "actual_cols": 0,
        "missing_cols": "",
        "extra_cols": "",
        "dtype_issues": "",
        "pk_duplicate_ratio": 0.0,
        "partition_col_in_file": False,
        "first_bad_partition": "",
        "last_good_partition": "",
        "partition_consistency_score": 100,
        "health_score": 100,
        "health_status": "OK",
        "error": "",
    }

    root = table_dir(table)
    if not root.is_dir():
        rec["health_score"] = 0
        rec["health_status"] = "MISSING"
        rec["error"] = "table directory not found"
        return rec

    parts = collect_partitions(root)
    rec["partitions"] = len(parts)
    rec["size_mb"] = dir_size_mb(root)

    total_files = 0
    for p in parts:
        total_files += len(list_parquet_files(root / p))
    rec["total_files"] = total_files

    if not parts or total_files == 0:
        rec["health_score"] = 0
        rec["health_status"] = "MISSING"
        rec["error"] = "no parquet files"
        return rec

    # 在每个分区收集 schema，找出第一个不一致 / 最后一个一致
    schema_expected_cols = set(table.schema.keys())
    schema_expected_dtypes = {
        k: schema_dtype_normalize(v) for k, v in table.schema.items()
    }

    last_good_partition = None
    first_bad_partition = None
    consistent_count = 0

    # 用第一个分区的 schema 做参考
    reference_cols: list[str] | None = None
    reference_set: set[str] | None = None

    partition_col_name = table.partition_by
    partition_col_in_file = None
    dtype_issues: list[dict] = []
    missing_cols_seen: set[str] = set()
    extra_cols_seen: set[str] = set()
    missing_cols_first: list[str] = []
    extra_cols_first: list[str] = []

    sample_partition_for_pk = None  # (path_to_parquet, partition_name)

    for part_name in parts:
        sub = root / part_name
        files = list_parquet_files(sub)
        if not files:
            continue
        sample_file = files[0]
        sch = safe_read_schema(sample_file)
        if sch is None:
            continue

        cols = list(sch.names)
        cols_set = set(cols)
        if reference_cols is None:
            reference_cols = cols
            reference_set = cols_set

        # 分区列是否在文件内（采样一次足够）
        if partition_col_in_file is None and partition_col_name:
            partition_col_in_file = partition_col_name in cols_set

        # 列集一致性：与 reference 比较（包含 _source 这种附加列也作"列集"比较）
        if cols_set == reference_set:
            consistent_count += 1
            last_good_partition = part_name
        elif first_bad_partition is None:
            first_bad_partition = part_name

        # 计算与 schema 的差异（基于该分区样本）
        missing_here = schema_expected_cols - cols_set
        extra_here = (
            cols_set
            - schema_expected_cols
            - {
                "fetch_date",
                "date",
                "report_date",
                "announce_date",
                "release_date",
                "survey_date",
                "ex_date",
                "effective_date",
            }
        )  # 允许的分区列

        # dtype 检查（只有 common 列）
        for col_name, exp_dtype in schema_expected_dtypes.items():
            if col_name not in cols_set:
                continue
            try:
                actual_type = sch.field(col_name).type
                actual_norm = normalize_dtype(actual_type)
            except Exception:
                continue
            if actual_norm != exp_dtype and not (
                actual_norm == "int" and exp_dtype == "float"
            ):
                # int→float 视为兼容（数值通用情况），不算 issue
                dtype_issues.append(
                    {
                        "col": col_name,
                        "expected": exp_dtype,
                        "actual": actual_norm,
                        "partition": part_name,
                    }
                )

        if missing_here:
            for c in missing_here:
                if c not in missing_cols_seen:
                    missing_cols_seen.add(c)
                    missing_cols_first.append(c)
        if extra_here:
            for c in extra_here:
                if c not in extra_cols_seen:
                    extra_cols_seen.add(c)
                    extra_cols_first.append(c)

        # 选第一个分区做 pk 采样
        if sample_partition_for_pk is None:
            sample_partition_for_pk = (str(sample_file), part_name)

    # 各项汇总
    rec["actual_cols"] = len(reference_cols) if reference_cols else 0
    rec["missing_cols"] = (
        json.dumps(missing_cols_first, ensure_ascii=False) if missing_cols_first else ""
    )
    rec["extra_cols"] = (
        json.dumps(extra_cols_first, ensure_ascii=False) if extra_cols_first else ""
    )
    rec["dtype_issues"] = (
        json.dumps(dtype_issues[:20], ensure_ascii=False) if dtype_issues else ""
    )

    # 分区列在文件
    rec["partition_col_in_file"] = bool(partition_col_in_file)

    # 一致性评分
    if parts:
        ratio = consistent_count / len(parts)
        rec["partition_consistency_score"] = round(ratio * 100, 1)
    else:
        rec["partition_consistency_score"] = 0

    rec["last_good_partition"] = last_good_partition or ""
    rec["first_bad_partition"] = first_bad_partition or ""

    # pk 重复率：取采样分区
    pk = list(table.primary_key) if table.primary_key else []
    if sample_partition_for_pk and pk and duckdb is not None:
        try:
            fp, part_name = sample_partition_for_pk
            cols_for_pk = [c for c in pk if c in (reference_cols or [])]
            if cols_for_pk:
                select_expr = ", ".join(f'"{c}"' for c in cols_for_pk)
                # 用 duckdb 直接 parquet_scan 读取
                q = (
                    f"SELECT count(*) AS total, count(*) - count(DISTINCT ({select_expr})) AS dup "
                    f"FROM parquet_scan('{fp}')"
                )
                row = duckdb.sql(q).fetchone()
                total, dup = row[0], row[1]
                rec["pk_duplicate_ratio"] = round(dup / total, 6) if total else 0.0
            else:
                rec["pk_duplicate_ratio"] = 0.0
        except Exception as e:  # pragma: no cover
            rec["pk_duplicate_ratio"] = -1.0
            rec["error"] = f"pk check failed: {e}"

    # 健康分计算
    score = 100
    if missing_cols_first:
        score -= 5 * len(missing_cols_first)
    if extra_cols_first:
        score -= 3 * len(extra_cols_first)
    if dtype_issues:
        # 限最多 5 个计入扣分（避免一列在多分区都不一致被惩罚过重）
        unique_dtype = {(d["col"], d["expected"], d["actual"]) for d in dtype_issues}
        for _ in list(unique_dtype)[:5]:
            score -= 5
    if rec["pk_duplicate_ratio"] > 0:
        score -= 15
    if not rec["partition_col_in_file"] and partition_col_name:
        score -= 10
    if rec["partition_consistency_score"] < 100:
        score -= 20
    score = max(0, min(100, score))
    rec["health_score"] = score
    rec["health_status"] = (
        "MISSING"
        if rec["health_score"] == 0 and "no parquet" in rec["error"]
        else "OK"
        if score >= 85
        else "WARN"
        if score >= 60
        else "BAD"
    )
    return rec


def write_drift(record: dict) -> None:
    """把每个漂移点（缺列、多列、dtype 不一致、分区列不在文件、分区不一致）写一行 jsonl。"""
    name = record["table"]
    base = {"table": name, "storage_layer": record["storage_layer"]}

    missing = json.loads(record["missing_cols"]) if record["missing_cols"] else []
    for c in missing:
        write_jsonl_line({**base, "type": "missing_col", "col": c})

    extra = json.loads(record["extra_cols"]) if record["extra_cols"] else []
    for c in extra:
        write_jsonl_line({**base, "type": "extra_col", "col": c})

    dtype_issues = json.loads(record["dtype_issues"]) if record["dtype_issues"] else []
    for d in dtype_issues:
        write_jsonl_line(
            {
                **base,
                "type": "dtype_mismatch",
                "col": d.get("col"),
                "expected": d.get("expected"),
                "actual": d.get("actual"),
                "partition": d.get("partition"),
            }
        )

    if record["partition_col_in_file"] is False:
        write_jsonl_line({**base, "type": "partition_col_missing_in_file"})

    if record["partition_consistency_score"] < 100:
        write_jsonl_line(
            {
                **base,
                "type": "partition_inconsistency",
                "score": record["partition_consistency_score"],
                "first_bad_partition": record["first_bad_partition"],
                "last_good_partition": record["last_good_partition"],
            }
        )

    if record["pk_duplicate_ratio"] > 0:
        write_jsonl_line(
            {**base, "type": "pk_duplicates", "ratio": record["pk_duplicate_ratio"]}
        )


def write_jsonl_line(obj: dict) -> None:
    with JSONL_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if JSONL_PATH.exists():
        JSONL_PATH.unlink()
    if CSV_PATH.exists():
        CSV_PATH.unlink()

    names = list_tables()
    records: list[dict] = []

    t_start = time.time()
    for idx, name in enumerate(names, 1):
        try:
            table = TABLES.get_or_none(name)
            rec = check_table(name, table)
        except Exception as e:
            rec = {
                "table": name,
                "storage_layer": "?",
                "partitions": 0,
                "total_files": 0,
                "size_mb": 0,
                "schema_cols": 0,
                "actual_cols": 0,
                "missing_cols": "",
                "extra_cols": "",
                "dtype_issues": "",
                "pk_duplicate_ratio": -1,
                "partition_col_in_file": False,
                "first_bad_partition": "",
                "last_good_partition": "",
                "partition_consistency_score": 0,
                "health_score": 0,
                "health_status": "BAD",
                "error": f"{type(e).__name__}: {e}",
            }
        records.append(rec)
        try:
            write_drift(rec)
        except Exception:
            pass

        if idx % 10 == 0 or idx == len(names):
            elapsed = time.time() - t_start
            print(
                f"[progress] {idx}/{len(names)} ({idx / len(names) * 100:.0f}%) "
                f"elapsed={elapsed:.1f}s",
                file=sys.stderr,
            )

    # write CSV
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
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    # write report
    write_report(records)

    print(f"[done] csv={CSV_PATH}", file=sys.stderr)
    print(f"[done] jsonl={JSONL_PATH}", file=sys.stderr)
    print(f"[done] report={REPORT_PATH}", file=sys.stderr)
    return 0


def write_report(records: list[dict]) -> None:
    total = len(records)
    missing = [r for r in records if r["health_status"] == "MISSING"]
    bad = [r for r in records if r["health_status"] == "BAD"]
    warn = [r for r in records if r["health_status"] == "WARN"]
    ok = [r for r in records if r["health_status"] == "OK"]
    exists = total - len(missing)

    # 分层统计
    by_layer: dict[str, dict] = {}
    for r in records:
        layer = r["storage_layer"]
        d = by_layer.setdefault(
            layer,
            {
                "total": 0,
                "exists": 0,
                "missing": 0,
                "ok": 0,
                "warn": 0,
                "bad": 0,
                "avg_score": 0.0,
                "scores": [],
            },
        )
        d["total"] += 1
        if r["health_status"] == "MISSING":
            d["missing"] += 1
        else:
            d["exists"] += 1
            d["scores"].append(r["health_score"])
            if r["health_status"] == "OK":
                d["ok"] += 1
            elif r["health_status"] == "WARN":
                d["warn"] += 1
            else:
                d["bad"] += 1

    for layer, d in by_layer.items():
        if d["scores"]:
            d["avg_score"] = round(sum(d["scores"]) / len(d["scores"]), 2)
        del d["scores"]

    # 异常列表（按评分升序）
    exceptions_sorted = sorted(
        [r for r in records if r["health_status"] in {"BAD", "MISSING", "WARN"}],
        key=lambda r: (r["health_score"], r["table"]),
    )

    lines: list[str] = []
    lines.append("# 数据质量盘点报告 — 阶段 1")
    lines.append("")
    lines.append(f"**生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("**扫描范围**: `data_cache/market_data/`")
    lines.append(f"**注册表数**: {total}")
    lines.append("")
    lines.append("## 1. 顶层摘要")
    lines.append("")
    lines.append(f"- 总注册表数: **{total}**")
    lines.append(f"- 实际存在: **{exists}** ({exists / total * 100:.1f}%)")
    lines.append(f"- 缺失: **{len(missing)}**")
    lines.append(f"- 健康 (≥85): **{len(ok)}**")
    lines.append(f"- 警告 (60-84): **{len(warn)}**")
    lines.append(f"- 异常 (<60 或 MISSING): **{len(bad) + len(missing)}**")
    lines.append("")
    lines.append("## 2. 按存储层分组统计")
    lines.append("")
    lines.append("| 存储层 | 总数 | 存在 | 缺失 | 健康 | 警告 | 异常 | 平均分 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for layer in sorted(by_layer.keys()):
        d = by_layer[layer]
        lines.append(
            f"| {layer} | {d['total']} | {d['exists']} | {d['missing']} | "
            f"{d['ok']} | {d['warn']} | {d['bad']} | {d['avg_score']} |"
        )
    lines.append("")
    lines.append("## 3. 异常表清单（按评分升序）")
    lines.append("")
    lines.append("| 表名 | 层 | 评分 | 状态 | 关键问题 |")
    lines.append("|---|---|---:|---|---|")
    for r in exceptions_sorted:
        problems = []
        if r["health_status"] == "MISSING":
            problems.append("目录/文件缺失")
        else:
            mc = json.loads(r["missing_cols"]) if r["missing_cols"] else []
            ec = json.loads(r["extra_cols"]) if r["extra_cols"] else []
            di = json.loads(r["dtype_issues"]) if r["dtype_issues"] else []
            if mc:
                problems.append(f"缺 {len(mc)} 列: " + ",".join(mc[:3]))
            if ec:
                problems.append(f"多 {len(ec)} 列: " + ",".join(ec[:3]))
            if di:
                problems.append(f"类型不一致 {len(di)} 处")
            if r["pk_duplicate_ratio"] > 0:
                problems.append(f"PK重复率 {r['pk_duplicate_ratio']:.4f}")
            if r["partition_col_in_file"] is False:
                problems.append("分区列不在文件内")
            if r["partition_consistency_score"] < 100:
                problems.append(f"分区一致性 {r['partition_consistency_score']}%")
        if r.get("error"):
            problems.append(f"err: {r['error'][:40]}")
        lines.append(
            f"| `{r['table']}` | {r['storage_layer']} | {r['health_score']} | "
            f"{r['health_status']} | " + "; ".join(problems) + " |"
        )
    lines.append("")
    lines.append("## 4. 多批运行不一致模式总结")
    lines.append("")
    lines.append("本阶段盘点发现的跨表/跨分区漂移模式：")
    lines.append("")
    # 自动总结常见模式
    pattern_count: dict[str, int] = {}
    pattern_examples: dict[str, list[str]] = {}
    for r in records:
        # 分区列缺失
        if r["health_status"] != "MISSING" and r["partition_col_in_file"] is False:
            key = "partition_col_missing_in_file"
            pattern_count[key] = pattern_count.get(key, 0) + 1
            pattern_examples.setdefault(key, []).append(r["table"])
        # 列集不一致
        if r["partition_consistency_score"] < 100:
            key = "partition_schema_drift"
            pattern_count[key] = pattern_count.get(key, 0) + 1
            pattern_examples.setdefault(key, []).append(r["table"])
        # dtype 漂移
        if r["dtype_issues"]:
            key = "dtype_drift"
            pattern_count[key] = pattern_count.get(key, 0) + 1
            pattern_examples.setdefault(key, []).append(r["table"])
        # 多余列
        if r["extra_cols"]:
            key = "extra_columns"
            pattern_count[key] = pattern_count.get(key, 0) + 1
            pattern_examples.setdefault(key, []).append(r["table"])
        # 缺失列
        if r["missing_cols"]:
            key = "missing_columns"
            pattern_count[key] = pattern_count.get(key, 0) + 1
            pattern_examples.setdefault(key, []).append(r["table"])
        # PK 重复
        if r["pk_duplicate_ratio"] > 0:
            key = "pk_duplicates"
            pattern_count[key] = pattern_count.get(key, 0) + 1
            pattern_examples.setdefault(key, []).append(r["table"])
        # 完全缺失
        if r["health_status"] == "MISSING":
            key = "table_missing"
            pattern_count[key] = pattern_count.get(key, 0) + 1
            pattern_examples.setdefault(key, []).append(r["table"])

    if not pattern_count:
        lines.append("- 未发现全局性漂移模式。")
    else:
        for k in sorted(pattern_count, key=lambda x: -pattern_count[x]):
            ex = pattern_examples[k]
            ex_str = ", ".join(f"`{t}`" for t in ex[:5])
            if len(ex) > 5:
                ex_str += f" … ({len(ex)} 表)"
            lines.append(f"- **{k}** — {pattern_count[k]} 表: {ex_str}")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(
        "完整 CSV: `data_cache/temp/research/audit_20260708/data_quality_report.csv`"
    )
    lines.append(
        "明细 JSONL: `data_cache/temp/research/audit_20260708/drifts_detail.jsonl`"
    )

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
