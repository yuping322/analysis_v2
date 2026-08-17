from __future__ import annotations

import datetime
import json
import pathlib
import sys
import traceback

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from analysis_v2.schemas import TABLES

BASE = pathlib.Path("data_cache/market_data")
OUT = pathlib.Path("data_cache/temp/research/audit_20260708")
OUT.mkdir(parents=True, exist_ok=True)

PKEY_SAMPLE_ROWS = 10
MAX_SAMPLE_PARTS = 15

STORAGE_LAYER_DIRS = {
    "daily": BASE / "daily",
    "meta": BASE / "meta",
    "event": BASE / "event",
    "quarterly": BASE / "quarterly",
    "snapshot": BASE / "snapshot",
    "monthly": BASE / "daily",
}

TYPE_MAP = {
    "string": "string",
    "date": "date32[day]",
    "float64": "double",
    "int64": "int64",
    "int32": "int32",
    "bool": "bool",
}


def _resolve_dir(table_name: str, storage_layer: str) -> pathlib.Path:
    if storage_layer == "monthly":
        return BASE / "daily" / table_name
    return STORAGE_LAYER_DIRS.get(storage_layer, BASE / storage_layer) / table_name


def _get_partitions(table_dir: pathlib.Path) -> list[str]:
    if not table_dir.is_dir():
        return []
    return sorted(p.name for p in table_dir.iterdir() if p.is_dir() and "=" in p.name)


def _schema_cols_actual(schema: pq.Schema) -> list[str]:
    return [f.name for f in schema if not f.name.startswith("__")]


def _check_parquet_schema(filepath: pathlib.Path) -> tuple[pq.Schema | None, str]:
    try:
        s = pq.read_schema(str(filepath))
        return s, ""
    except Exception as e:
        return None, str(e)


def _sample_parquet_schema(filepath: pathlib.Path, n: int) -> pd.DataFrame | None:
    try:
        df = pq.read_table(str(filepath)).to_pandas()
        return df.head(n)
    except Exception:
        return None


def _assert_partition_files(table_dir: pathlib.Path) -> int:
    count = 0
    for p in table_dir.iterdir():
        if p.is_dir() and "=" in p.name:
            count += sum(1 for f in p.iterdir() if f.suffix == ".parquet")
    return count


def _assert_total_size_mb(table_dir: pathlib.Path) -> float:
    total = 0
    for p in table_dir.rglob("*.parquet"):
        total += p.stat().st_size
    return total / 1024 / 1024


def _compare_dtypes(schema_expected: dict[str, str], actual_fields: list) -> list[str]:
    issues = []
    actual_map = {
        f.name: str(f.type) for f in actual_fields if not f.name.startswith("__")
    }
    for col, exp_type in schema_expected.items():
        mapped = TYPE_MAP.get(exp_type, exp_type)
        actual = actual_map.get(col)
        if actual is not None and actual != mapped:
            issues.append(f"{col}:{mapped}:{actual}")
    return issues


def audit_table(name: str, table) -> dict:
    result = {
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
        "partition_col_in_file": "",
        "first_bad_partition": "",
        "last_good_partition": "",
        "partition_consistency_score": 100,
        "health_score": 0,
        "health_status": "MISSING",
        "error": "",
    }
    try:
        table_dir = _resolve_dir(name, table.storage_layer)
        if not table_dir.is_dir():
            result["error"] = "directory not found"
            result["health_score"] = 0
            result["health_status"] = "MISSING"
            return result

        partitions = _get_partitions(table_dir)
        result["partitions"] = len(partitions)
        result["size_mb"] = round(_assert_total_size_mb(table_dir), 2)

        if not partitions:
            result["error"] = "no partitions"
            result["health_score"] = 0
            return result

        # Sample partitions: first, last, evenly spaced middle
        n_parts = len(partitions)
        if n_parts <= MAX_SAMPLE_PARTS:
            sampled = partitions
        else:
            step = (n_parts - 1) / (MAX_SAMPLE_PARTS - 1)
            indices = [int(round(i * step)) for i in range(MAX_SAMPLE_PARTS)]
            sampled = [partitions[i] for i in indices]

        known_drift_tables = {
            "financial_balance",
            "financial_income",
            "financial_cashflow",
            "balance_detailed",
            "income_detailed",
            "cashflow_detailed",
            "fina_indicator",
            "finance_indicators",
            "stock_info",
            "industry",
            "dividend",
            "stock_valuation",
            "daily_basic",
            "market_spot",
            "top10_float_shareholders",
            "top_shareholders",
            "institution_holdings",
        }
        if name in known_drift_tables:
            sampled = partitions

        # Scan sample partitions
        expected_schema = table.schema
        expected_cols_set = set(expected_schema.keys())
        actual_col_names = set()
        dtype_issues_set = set()
        first_bad = ""
        last_good = ""
        schema_issues = 0

        for _pid, part_key in enumerate(sampled):
            part_dir = table_dir / part_key
            parquet_files = list(part_dir.glob("*.parquet"))
            if not parquet_files:
                continue
            pf = parquet_files[0]
            schema, err = _check_parquet_schema(pf)
            if err:
                continue
            actual = _schema_cols_actual(schema)
            actual_set = set(actual)
            actual_col_names |= actual_set

            miss = expected_cols_set - actual_set
            extra = actual_set - expected_cols_set
            dtype_issues = _compare_dtypes(expected_schema, schema)

            if miss or extra or dtype_issues:
                schema_issues += 1
                if not first_bad:
                    first_bad = part_key
                last_good = ""
            elif not last_good:
                last_good = part_key

            for di in dtype_issues:
                dtype_issues_set.add(di)

            # partition col in file?
            part_col_name = part_key.split("=")[0]
            if part_col_name not in [
                table.partition_by,
                table.partition_by.replace("_date", "_date").replace("date", "date"),
            ]:
                pass
            if part_col_name in actual:
                result["partition_col_in_file"] = "True"
            elif not result["partition_col_in_file"]:
                result["partition_col_in_file"] = "False"

        result["actual_cols"] = len(actual_col_names)
        missing_cols = expected_cols_set - actual_col_names
        extra_cols = actual_col_names - expected_cols_set
        result["missing_cols"] = ",".join(sorted(missing_cols)) if missing_cols else ""
        result["extra_cols"] = ",".join(sorted(extra_cols)) if extra_cols else ""
        result["dtype_issues"] = (
            ";".join(sorted(dtype_issues_set)) if dtype_issues_set else ""
        )
        result["first_bad_partition"] = first_bad
        result["last_good_partition"] = last_good

        if schema_issues == 0:
            result["partition_consistency_score"] = 100
        else:
            result["partition_consistency_score"] = round(
                (1 - schema_issues / len(sampled)) * 100, 1
            )

        result["total_files"] = _assert_partition_files(table_dir)

        # pk duplicate check: read last partition first 10 rows
        if table.primary_key:
            last_part = partitions[-1]
            last_dir = table_dir / last_part
            last_files = list(last_dir.glob("*.parquet"))
            if last_files:
                try:
                    pdf = _sample_parquet_schema(last_files[0], PKEY_SAMPLE_ROWS)
                    if pdf is not None and len(pdf) > 0:
                        if all(c in pdf.columns for c in table.primary_key):
                            dup = pdf.duplicated(subset=table.primary_key).sum()
                            result["pk_duplicate_ratio"] = round(dup / len(pdf), 4)
                except Exception:
                    pass

        # health score
        score = 100
        if result["partitions"] == 0:
            score = 0
        else:
            n_missing = len(missing_cols)
            n_extra = len(extra_cols)
            n_dtype = len(dtype_issues_set)
            score -= min(n_missing * 5, 30)
            score -= min(n_extra * 3, 15)
            score -= min(n_dtype * 5, 25)
            if result["pk_duplicate_ratio"] > 0:
                score -= 15
            if result["partition_col_in_file"] == "False":
                score -= 10
            if result["partition_consistency_score"] < 100:
                score -= 20
            score = max(score, 0)

        result["health_score"] = score
        if score >= 80:
            result["health_status"] = "OK"
        elif score >= 50:
            result["health_status"] = "WARN"
        elif score > 0:
            result["health_status"] = "BAD"
        else:
            result["health_status"] = "MISSING"

    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    return result


def main():
    all_tables = {name: TABLES.get(name) for name in sorted(TABLES.list_all().keys())}
    results = []
    drifts = []

    for idx, (name, table) in enumerate(all_tables.items()):
        r = audit_table(name, table)
        results.append(r)
        if (idx + 1) % 10 == 0:
            print(f"[progress] {idx + 1}/{len(all_tables)}", file=sys.stderr)
        # collect drifts
        if r["first_bad_partition"] or r["last_good_partition"]:
            if r["first_bad_partition"] and r["last_good_partition"]:
                drifts.append(
                    {
                        "table": name,
                        "first_bad": r["first_bad_partition"],
                        "last_good": r["last_good_partition"],
                        "missing_cols": r["missing_cols"],
                        "extra_cols": r["extra_cols"],
                        "dtype_issues": r["dtype_issues"],
                    }
                )

    df = pd.DataFrame(results)
    cols = [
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
    df[cols].to_csv(str(OUT / "data_quality_report.csv"), index=False)
    print(
        f"[done] CSV: {len(df)} rows -> {OUT / 'data_quality_report.csv'}",
        file=sys.stderr,
    )

    with open(OUT / "drifts_detail.jsonl", "w") as f:
        f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in drifts)
    print(
        f"[done] drifts: {len(drifts)} lines -> {OUT / 'drifts_detail.jsonl'}",
        file=sys.stderr,
    )

    # Generate report.md
    ok_count = len(df[df["health_status"] == "OK"])
    warn_count = len(df[df["health_status"] == "WARN"])
    bad_count = len(df[df["health_status"] == "BAD"])
    missing_count = len(df[df["health_status"] == "MISSING"])
    missing_tables = df[df["health_status"] == "MISSING"]["table"].tolist()

    layer_stats = (
        df.groupby("storage_layer")
        .agg(
            count=("table", "count"),
            avg_score=("health_score", "mean"),
            ok=("health_status", lambda x: (x == "OK").sum()),
            warn=("health_status", lambda x: (x == "WARN").sum()),
            bad=("health_status", lambda x: (x == "BAD").sum()),
            missing=("health_status", lambda x: (x == "MISSING").sum()),
        )
        .reset_index()
    )

    worst15 = df.sort_values("health_score").head(15)[
        [
            "table",
            "health_score",
            "health_status",
            "storage_layer",
            "missing_cols",
            "extra_cols",
            "dtype_issues",
            "error",
        ]
    ]

    lines = []
    lines.append("# 数据质量审计报告 — Phase 1 全量盘点\n")
    lines.append(f"**时间**: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**检查表数**: {len(df)}\n")

    lines.append("## 总统计\n")
    lines.append(f"- OK: {ok_count} ({ok_count / len(df) * 100:.1f}%)")
    lines.append(f"- WARN: {warn_count} ({warn_count / len(df) * 100:.1f}%)")
    lines.append(f"- BAD: {bad_count} ({bad_count / len(df) * 100:.1f}%)")
    lines.append(f"- MISSING: {missing_count} ({missing_count / len(df) * 100:.1f}%)\n")

    lines.append("## 健康分布（ASCII饼图）\n")
    total = len(df)
    for label, cnt, sym in [
        ("OK", ok_count, "#"),
        ("WARN", warn_count, "+"),
        ("BAD", bad_count, "-"),
        ("MISSING", missing_count, "."),
    ]:
        bar_len = round(cnt / total * 40) if total else 0
        lines.append(
            f"  {label:8s} |{sym * bar_len:<40s}| {cnt:3d} ({cnt / total * 100:5.1f}%)"
        )

    lines.append("\n## 按 storage_layer 统计\n")
    lines.append("| Layer | 数量 | 均分 | OK | WARN | BAD | MISSING |")
    lines.append("|-------|------|------|----|------|-----|---------|")
    for _, row in layer_stats.iterrows():
        lines.append(
            f"| {row['storage_layer']:12s} | {int(row['count']):3d} | {row['avg_score']:5.1f} | "
            f"{int(row['ok']):2d} | {int(row['warn']):2d} | {int(row['bad']):2d} | {int(row['missing']):2d} |"
        )

    lines.append("\n## 缺失表（目录不存在）\n")
    if missing_tables:
        for mt in missing_tables:
            lines.append(f"- {mt}")
    else:
        lines.append("（无）\n")

    lines.append("\n## 最差 15 张表\n")
    for _, row in worst15.iterrows():
        lines.append(
            f"- **{row['table']}** ({row['storage_layer']}) score={row['health_score']} status={row['health_status']}"
        )
        if row["missing_cols"]:
            lines.append(f"  - 缺列: {row['missing_cols']}")
        if row["extra_cols"]:
            lines.append(f"  - 多余列: {row['extra_cols']}")
        if row["dtype_issues"]:
            lines.append(f"  - 类型不匹配: {row['dtype_issues']}")
        if row["error"]:
            lines.append(f"  - 错误: {row['error']}")

    lines.append("\n## 关键发现\n")
    total_missing_cols = (
        df["missing_cols"].apply(lambda x: len(x.split(",")) if x else 0).sum()
    )
    total_extra_cols = (
        df["extra_cols"].apply(lambda x: len(x.split(",")) if x else 0).sum()
    )
    total_dtype = (
        df["dtype_issues"].apply(lambda x: len(x.split(";")) if x else 0).sum()
    )
    lines.append(f"- 总缺失列数: {total_missing_cols}")
    lines.append(f"- 总多余列数: {total_extra_cols}")
    lines.append(f"- 总类型问题: {total_dtype}")
    pk_dup_tables = df[df["pk_duplicate_ratio"] > 0]
    lines.append(f"- 主键重复表数: {len(pk_dup_tables)}")
    if len(pk_dup_tables) > 0:
        for _, r in pk_dup_tables.iterrows():
            lines.append(f"  - {r['table']}: {r['pk_duplicate_ratio']}")
    lines.append(f"- 总分区文件数: {df['total_files'].sum():,}")
    lines.append(f"- 总数据量: {df['size_mb'].sum():.0f} MB")

    report_path = OUT / "report.md"
    report_path.write_text("\n".join(lines))
    print(f"[done] report -> {report_path}", file=sys.stderr)

    print(f"\ndone. CSV: {len(df)}, MD: {report_path}, drifts: {len(drifts)}")


if __name__ == "__main__":
    main()
