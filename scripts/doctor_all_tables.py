"""数据全景质量检查脚本（只读调研，不修改任何数据）

依次检查 ~80+ 张表的：
  1. 是否存在（目录/分区）
  2. 分区数量和日期范围
  3. 实际列与 schema 定义的差异（多余/缺失列）
  4. 每列数据类型的实际一致性
  5. 每列空值比例
  6. 主键唯一性
  7. 行数、大小、健康度评分

用法：
    uv run python3 scripts/doctor_all_tables.py
    uv run python3 scripts/doctor_all_tables.py --focus stock_daily  # 只看单表
    uv run python3 scripts/doctor_all_tables.py --json              # JSON 输出
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
import traceback

import pandas as pd

# ── 项目路径 ──────────────────────────────────────────────
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.core.store import StoreManager
from analysis_v2.schemas import TABLES, list_tables

CACHE_DIR = PROJECT_ROOT / "data_cache"
MARKET_DATA_DIR = CACHE_DIR / "market_data"


def _load_store() -> StoreManager | None:
    try:
        return StoreManager(base_dir=str(MARKET_DATA_DIR))
    except Exception:
        return None


def check_partition_dir_exists(
    storage_layer: str, table_name: str
) -> pathlib.Path | None:
    """直接检查 Parquet 目录是否存在（不依赖 StoreManager）"""
    p = MARKET_DATA_DIR / storage_layer / table_name
    if p.exists() and p.is_dir():
        return p
    return None


def list_direct_partitions(storage_layer: str, table_name: str) -> list[str]:
    """直接扫描 Hive 分区目录（例如 date=2026-01-01）"""
    base = MARKET_DATA_DIR / storage_layer / table_name
    if not base.exists():
        return []
    parts = []
    for entry in sorted(base.iterdir()):
        if entry.is_dir() and "=" in entry.name:
            parts.append(entry.name.split("=", 1)[1])
    return parts


def read_one_partition(
    storage_layer: str, table_name: str, partition_value: str
) -> pd.DataFrame | None:
    """直接读一个分区的 parquet 文件（轻量，只读少量行）"""
    base = MARKET_DATA_DIR / storage_layer / table_name
    part_dir = base / f"{'date'}={partition_value}"
    # Try various partition column names
    for col in (
        "date",
        "report_date",
        "announce_date",
        "release_date",
        "fetch_date",
        "ex_date",
        "effective_date",
        "pub_date",
        "survey_date",
        "trade_date",
        "disclosure_date",
        "q_date",
    ):
        d = base / f"{col}={partition_value}"
        if d.exists():
            part_dir = d
            break
    if not part_dir.exists():
        return None
    parquets = list(part_dir.glob("*.parquet"))
    if not parquets:
        return None
    try:
        return pd.read_parquet(parquets[0])
    except Exception:
        return None


def read_table_sample(storage_layer: str, table_name: str) -> pd.DataFrame | None:
    """读一张表的某个分区样本（找第一个分区）"""
    parts = list_direct_partitions(storage_layer, table_name)
    if not parts:
        return None
    return read_one_partition(storage_layer, table_name, parts[0])


def check_schema_cols(sample: pd.DataFrame, expected_cols: dict[str, str]) -> dict:
    """检查实际列 vs schema 列"""
    actual = set(sample.columns) if sample is not None else set()
    expected = set(expected_cols.keys())
    missing = expected - actual
    extra = actual - expected
    return {"missing_cols": sorted(missing), "extra_cols": sorted(extra)}


def check_dtype_consistency(
    sample: pd.DataFrame, expected_cols: dict[str, str]
) -> list[dict]:
    """检查实际 dtype 与 schema 定义的差异"""
    if sample is None or sample.empty:
        return []
    issues = []
    for col, expected_type in expected_cols.items():
        if col in sample.columns:
            actual_dtype = str(sample[col].dtype)
            # fuzzy match: float64 vs float64, int64 vs int64, string vs object, date vs object
            ok = False
            if expected_type == "string" and "object" in actual_dtype:
                ok = True
            elif expected_type == "date" and "object" in actual_dtype:
                ok = True
            elif expected_type == "bool" and (
                "bool" in actual_dtype or "object" in actual_dtype
            ):
                ok = True
            elif expected_type in actual_dtype:
                ok = True

            if not ok:
                issues.append(
                    {"column": col, "expected": expected_type, "actual": actual_dtype}
                )
    return issues


def check_null_ratio(
    sample: pd.DataFrame, expected_cols: dict[str, str]
) -> dict[str, float]:
    """返回每列空值比例"""
    if sample is None or sample.empty:
        return {}
    result = {}
    for col in expected_cols:
        if col in sample.columns:
            result[col] = round(float(sample[col].isna().mean()), 4)
    return result


def check_pk_uniqueness(sample: pd.DataFrame, pk: list[str]) -> dict:
    """检查主键唯一性"""
    if sample is None or sample.empty or not pk:
        return {"unique": True, "total": 0, "duplicates": 0}
    pk_present = [c for c in pk if c in sample.columns]
    if not pk_present:
        return {
            "unique": None,
            "total": len(sample),
            "duplicates": None,
            "reason": "pk_cols_missing",
        }
    dup_count = int(sample.duplicated(subset=pk_present).sum())
    return {
        "unique": dup_count == 0,
        "total": len(sample),
        "duplicates": dup_count,
    }


def estimate_table_size(storage_layer: str, table_name: str) -> dict:
    """估算表的大小和文件数"""
    base = MARKET_DATA_DIR / storage_layer / table_name
    if not base.exists():
        return {"files": 0, "size_mb": 0.0}
    total_size = 0
    total_files = 0
    for f in base.rglob("*.parquet"):
        if f.is_file():
            total_size += f.stat().st_size
            total_files += 1
    return {"files": total_files, "size_mb": round(total_size / (1024 * 1024), 2)}


def score_health(checks: dict) -> tuple[int, str]:
    """对表评分：0-100"""
    score = 100
    reasons = []

    if not checks.get("exists"):
        return 0, "table_not_found"

    if checks.get("partitions", 0) == 0:
        score -= 30
        reasons.append("no_partitions")

    if checks.get("schema_mismatch", {}).get("missing_cols"):
        n = len(checks["schema_mismatch"]["missing_cols"])
        score -= min(n * 5, 30)
        reasons.append(f"{n}_missing_cols")

    if checks.get("schema_mismatch", {}).get("extra_cols"):
        n = len(checks["schema_mismatch"]["extra_cols"])
        score -= min(n * 3, 15)
        reasons.append(f"{n}_extra_cols")

    if checks.get("dtype_issues"):
        n = len(checks["dtype_issues"])
        score -= min(n * 5, 25)
        reasons.append(f"{n}_dtype_mismatch")

    if checks.get("pk_check", {}).get("unique") is False:
        score -= 15
        reasons.append("pk_not_unique")

    if checks.get("pk_check", {}).get("unique") is None:
        score -= 5
        reasons.append("pk_col_missing")

    null_ratio = checks.get("null_ratios", {})
    if null_ratio:
        high_null = [
            c for c, r in null_ratio.items() if r > 0.5 and c not in ("_source",)
        ]
        if high_null:
            score -= min(len(high_null) * 3, 15)
            reasons.append(f"{len(high_null)}_high_null_cols")

    return max(score, 0), "; ".join(reasons)


def check_table(table_name: str, store: StoreManager | None) -> dict:
    """对单张表执行全量检查"""
    schema_def = TABLES.get_or_none(table_name)
    if schema_def is None:
        return {"table": table_name, "error": "not_registered", "exists": False}

    storage_layer = schema_def.storage_layer
    partition_by = schema_def.partition_by
    pk = schema_def.primary_key
    pk_list = [pk] if isinstance(pk, str) else list(pk or [])
    expected_cols = dict(schema_def.schema)

    # 1. 存在性检查
    dir_path = check_partition_dir_exists(storage_layer, table_name)
    if dir_path is None and storage_layer == "quarterly":
        # fallback: quarterly tables might be under event/
        dir_path = check_partition_dir_exists("event", table_name)
        if dir_path:
            storage_layer = "event"

    exists = dir_path is not None

    result: dict = {
        "table": table_name,
        "storage_layer": storage_layer,
        "partition_by": partition_by,
        "primary_key": pk_list,
        "expected_cols": len(expected_cols),
        "exists": exists,
    }

    if not exists:
        result["score"] = 0
        result["health"] = "table_not_found"
        return result

    # 2. 分区列表
    parts = list_direct_partitions(storage_layer, table_name)
    if not parts and storage_layer == "event":
        parts = list_direct_partitions("event", table_name)
    result["partitions"] = len(parts)
    if parts:
        result["date_range"] = {"first": parts[0], "last": parts[-1]}

    # 3. 大小
    size_info = estimate_table_size(storage_layer, table_name)
    result.update(size_info)

    # 4. 读一个样本分区
    sample = read_table_sample(storage_layer, table_name)
    if sample is None and storage_layer == "event":
        sample = read_table_sample("event", table_name)

    if sample is not None:
        result["actual_cols"] = len(sample.columns)
        result["actual_rows"] = len(sample)

    # 5. Schema 差异
    schema_check = check_schema_cols(sample, expected_cols)
    result["schema_mismatch"] = schema_check

    # 6. 数据类型一致性
    dtype_issues = check_dtype_consistency(sample, expected_cols)
    result["dtype_issues"] = dtype_issues

    # 7. 空值比例
    null_ratios = check_null_ratio(sample, expected_cols)
    result["null_ratios"] = null_ratios

    # 8. 主键唯一性
    pk_check = check_pk_uniqueness(sample, pk_list)
    result["pk_check"] = pk_check

    # 9. 健康度评分
    score, health = score_health(result)
    result["score"] = score
    result["health"] = health

    return result


def main():
    import argparse

    parser = argparse.ArgumentParser(description="数据全景质量检查（只读）")
    parser.add_argument("--focus", type=str, default=None, help="只检查某张表")
    parser.add_argument("--json", action="store_true", help="JSON 格式输出")
    parser.add_argument("--min-score", type=int, default=0, help="只显示低于该分数的表")
    args = parser.parse_args()

    store = _load_store()
    all_tables = list_tables()

    if args.focus:
        if args.focus not in all_tables:
            print(f"表 '{args.focus}' 未注册。可用表: {all_tables}")
            sys.exit(1)
        all_tables = [args.focus]

    start = time.time()
    results = []
    errors = []

    for _i, name in enumerate(all_tables):
        try:
            r = check_table(name, store)
            results.append(r)
        except Exception as e:
            errors.append(
                {"table": name, "error": str(e), "traceback": traceback.format_exc()}
            )
            results.append(
                {"table": name, "error": str(e), "exists": False, "score": 0}
            )

    elapsed = time.time() - start

    # ── 输出 ──
    if args.json:
        output = {
            "summary": {
                "total": len(all_tables),
                "errors": len(errors),
                "elapsed_sec": round(elapsed, 1),
            },
            "tables": results,
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return

    # 终端输出
    print(f"\n{'=' * 80}")
    print("  数据全景质量检查报告")
    print(f"  检查 {len(all_tables)} 张表，耗时 {elapsed:.1f}s，错误 {len(errors)}")
    print(f"{'=' * 80}\n")

    # 统计
    exists = [r for r in results if r.get("exists")]
    not_exists = [r for r in results if not r.get("exists")]
    healthy = [r for r in results if r.get("score", 0) >= 80]
    warn = [r for r in results if 50 <= r.get("score", 0) < 80]
    bad = [r for r in results if 0 < r.get("score", 0) < 50]

    print(f"  存在: {len(exists)}  |  不存在: {len(not_exists)}")
    print(
        f"  健康(≥80): {len(healthy)}  |  警告(50-79): {len(warn)}  |  异常(<50): {len(bad)}"
    )
    print()

    # 按评分排序输出
    def sort_key(r):
        return r.get("score", 0)

    for r in sorted(results, key=sort_key):
        name = r["table"]
        score = r.get("score", 0)
        exists = r.get("exists", False)
        parts = r.get("partitions", 0)
        files = r.get("files", 0)
        size = r.get("size_mb", 0)
        health = r.get("health", "")

        if args.min_score and score >= args.min_score:
            continue

        # 评分标记
        if score >= 80:
            badge = "OK"
        elif score >= 50:
            badge = "WARN"
        elif score > 0:
            badge = "BAD"
        else:
            badge = "MISSING"

        if not exists:
            print(f"  [{badge:>7}] {name:35s}  不存在")
            continue

        line = f"  [{badge:>7}] {name:35s}  partitions={parts:<4} files={files:<5} {size:>8.1f}MB  score={score:>3}"
        if health:
            line += f"  ({health})"
        print(line)

        # 详细信息（仅警告和异常）
        if score < 80:
            sm = r.get("schema_mismatch", {})
            if sm.get("missing_cols"):
                print(f"         缺失列: {sm['missing_cols']}")
            if sm.get("extra_cols"):
                print(f"         多余列: {sm['extra_cols']}")
            di = r.get("dtype_issues", [])
            if di:
                for x in di:
                    print(
                        f"         dtype不一致: {x['column']} 期望={x['expected']} 实际={x['actual']}"
                    )
            pk = r.get("pk_check", {})
            if pk.get("unique") is False:
                print(f"         主键重复: {pk['duplicates']}/{pk['total']} 行")
            nulls = r.get("null_ratios", {})
            high_nulls = {c: v for c, v in nulls.items() if v > 0.5 and c != "_source"}
            if high_nulls:
                print(f"         高空值列 (>50%): {high_nulls}")

    if errors:
        print(f"\n{'─' * 80}")
        print(f"  错误 ({len(errors)}):")
        for e in errors:
            print(f"    {e['table']}: {e['error']}")

    print(f"\n{'=' * 80}\n")


if __name__ == "__main__":
    main()
