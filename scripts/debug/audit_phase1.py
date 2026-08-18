#!/usr/bin/env python3
"""Phase 1: Full data quality audit — 109 registered tables, one row per table to CSV + JSONL drift details + report.md."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

# ── paths ──────────────────────────────────────────────────────────────
PROJECT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
CACHE = PROJECT / "data_cache"
MARKET = CACHE / "market_data"
OUT_DIR = CACHE / "temp" / "research" / "audit_20260708"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUT_DIR / "data_quality_report.csv"
JSONL_PATH = OUT_DIR / "drifts_detail.jsonl"
MD_PATH = OUT_DIR / "report.md"

sys.path.insert(0, str(PROJECT))
from analysis_v2.schemas import TABLES

# ── helpers ───────────────────────────────────────────────────────────


def _load_schema_meta(p: Path) -> tuple[list[str], dict[str, str]] | None:
    """Read Parquet schema from first .parquet file in partition dir p."""
    parquets = list(p.rglob("*.parquet"))
    if not parquets:
        return None
    schema = pq.read_schema(parquets[0])
    cols = schema.names
    dtypes = {f.name: str(f.type) for f in schema}
    return cols, dtypes


def _sample_partitions(parts: list[Path], max_scan: int = 500) -> list[Path]:
    """Sample partitions — full scan for small sets, sparse for 5000+."""
    n = len(parts)
    if n <= max_scan:
        return parts
    # first 20 + last 20 + 3-5 midpoints
    selected = set(range(20))
    selected.update(range(n - 20, n))
    mid = n // 2
    selected.update([mid - 1, mid, mid + 1])
    return [parts[i] for i in sorted(selected)]


def _count_files(parts: list[Path]) -> int:
    return sum(1 for p in parts for _ in p.rglob("*.parquet"))


def _size_mb(parts: list[Path]) -> float:
    total = 0
    for p in parts:
        for f in p.rglob("*.parquet"):
            total += f.stat().st_size
    return total / (1024 * 1024)


_DTYPE_ALIASES = [
    ("double", "float64"),
    ("float", "float32"),
    ("int32", "int32"),
    ("int64", "int64"),
    ("long", "int64"),
    ("date32[day]", "date"),
    ("date", "date"),
    ("string", "object"),
    ("utf8", "object"),
    ("large_string", "object"),
]


def _normalise_dtype(s: str) -> str:
    s = s.lower()
    s = s.replace("[ms]", "").replace("[us]", "").replace("[ns]", "")
    for alias, canonical in _DTYPE_ALIASES:
        if s == alias:
            return canonical
        if s.startswith(alias + "[") or s == alias:
            return canonical
    return s


def _detect_dtype_issues(
    registered: dict[str, str], actual: dict[str, str]
) -> list[str]:
    issues = []
    for col, reg_dtype in registered.items():
        act_dtype = actual.get(col)
        if act_dtype is None:
            continue
        reg_norm = _normalise_dtype(reg_dtype)
        act_norm = _normalise_dtype(act_dtype)
        # Both timestamp variants
        if reg_norm.startswith("timestamp") and act_norm.startswith("timestamp"):
            continue
        if reg_norm.startswith("decimal") and act_norm.startswith("decimal"):
            continue
        if reg_norm != act_norm:
            issues.append(f"{col}: reg={reg_dtype} act={act_dtype}")
    return issues


def _check_partition_col_in_file(cols: list[str], partition_by: str | None) -> bool:
    if partition_by is None:
        return True
    # partition col might appear as itself or alias; just check membership
    return partition_by in cols


# ── main ──────────────────────────────────────────────────────────────


def run():
    drift_records: list[dict] = []
    rows: list[dict] = []
    all_tables = sorted(TABLES.list_all().items())
    total = len(all_tables)
    t0 = time.time()

    for idx, (name, table) in enumerate(all_tables):
        row = {"table": name, "storage_layer": table.storage_layer, "error": ""}
        for k in [
            "partitions",
            "total_files",
            "size_mb",
            "expected_cols",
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
        ]:
            row[k] = ""

        try:
            base_dir = MARKET / table.storage_layer / name
            if not base_dir.exists():
                row["error"] = "directory_not_found"
                row["health_score"] = 0
                row["health_status"] = "bad"
                rows.append(row)
                continue

            parts = sorted(
                [d for d in base_dir.iterdir() if d.is_dir() and "=" in d.name]
            )
            if not parts:
                row["error"] = "no_partitions"
                row["health_score"] = 0
                row["health_status"] = "bad"
                rows.append(row)
                continue

            row["partitions"] = len(parts)

            # Sample partitions
            sampled = _sample_partitions(parts, max_scan=500)

            # Scan schema across sampled partitions
            schema_records = []
            for p in sampled:
                meta = _load_schema_meta(p)
                if meta is not None:
                    schema_records.append((p.name, meta[0], meta[1]))

            row["total_files"] = _count_files(parts)
            row["size_mb"] = round(_size_mb(parts), 3)

            # Column consistency across partitions
            if schema_records:
                all_col_sets = [set(r[1]) for r in schema_records]
                first_cols = schema_records[0][1]
                expected_cols_set = set(first_cols)
                row["expected_cols"] = len(first_cols)
                row["actual_cols"] = (
                    len(set.union(*all_col_sets)) if all_col_sets else 0
                )

                # Missing / extra vs first partition
                extra = set()
                for cs in all_col_sets[1:]:
                    extra.update(cs - expected_cols_set)
                missing_cols = []
                extra_cols = list(extra)
                row["extra_cols"] = len(extra_cols)

                # Also check against registered schema
                reg_schema = table.schema or {}
                if reg_schema:
                    expected = set(reg_schema.keys())
                    actual = set.union(*all_col_sets) if all_col_sets else set()
                    missing_from_reg = expected - actual
                    extra_from_file = actual - expected
                    if missing_from_reg:
                        missing_cols = list(missing_from_reg)
                    if extra_from_file:
                        extra_cols = list(set(extra_cols + list(extra_from_file)))

                row["missing_cols"] = missing_cols
                row["extra_cols"] = extra_cols

                # Dtype issues — compare registered schema to actual
                dtypes_issues = []
                if reg_schema:
                    # Pick a representative partition's dtypes (the last one)
                    representative_dtypes = schema_records[-1][2]
                    dtypes_issues = _detect_dtype_issues(
                        reg_schema, representative_dtypes
                    )
                row["dtype_issues"] = dtypes_issues

                # Partition consistency score
                consistent_count = 1
                for i in range(1, len(schema_records)):
                    if set(schema_records[i][1]) == set(schema_records[i - 1][1]):
                        consistent_count += 1
                row["partition_consistency_score"] = (
                    round(consistent_count / len(schema_records) * 100, 1)
                    if schema_records
                    else 100.0
                )

                # Drift detection — first time column set changes
                first_partition_name = schema_records[0][0]
                first_partition_cols = schema_records[0][1]
                last_good = first_partition_name
                first_bad = None
                if len(schema_records) > 1:
                    for j in range(1, len(schema_records)):
                        prev_set = set(schema_records[j - 1][1])
                        cur_set = set(schema_records[j][1])
                        cur_name = schema_records[j][0]
                        cur_cols = schema_records[j][1]
                        prev_cols = schema_records[j - 1][1]
                        if cur_set != prev_set:
                            first_bad = cur_name
                            # Record drift event
                            added = list(cur_set - prev_set)
                            removed = list(prev_set - cur_set)

                            # Find dtype changes
                            dtype_changed = []
                            prev_dtypes = schema_records[j - 1][2]
                            cur_dtypes = schema_records[j][2]
                            for col in prev_cols:
                                if col in cur_cols and prev_dtypes.get(
                                    col
                                ) != cur_dtypes.get(col):
                                    dtype_changed.append(
                                        f"{col}({prev_dtypes[col]}->{cur_dtypes[col]})"
                                    )

                            drift_records.append(
                                {
                                    "table": name,
                                    "partition": cur_name,
                                    "type": "column_added",
                                    "columns": added,
                                    "prior_cols": prev_cols,
                                    "posterior_cols": cur_cols,
                                }
                            )
                            drift_records.append(
                                {
                                    "table": name,
                                    "partition": cur_name,
                                    "type": "column_removed",
                                    "columns": removed,
                                    "prior_cols": prev_cols,
                                    "posterior_cols": cur_cols,
                                }
                            )
                            if dtype_changed:
                                drift_records.append(
                                    {
                                        "table": name,
                                        "partition": cur_name,
                                        "type": "dtype_change",
                                        "columns": dtype_changed,
                                        "prior_cols": prev_cols,
                                        "posterior_cols": cur_cols,
                                    }
                                )
                            break
                        last_good = cur_name
                else:
                    last_good = first_partition_name

                row["first_bad_partition"] = first_bad or ""
                row["last_good_partition"] = last_good

                # Partition col in file
                row["partition_col_in_file"] = _check_partition_col_in_file(
                    first_cols, table.partition_by
                )

                # PK duplicate check — read last partition's first parquet
                pk_dup_ratio = 0.0
                try:
                    last_part = parts[-1]
                    parq = sorted(last_part.rglob("*.parquet"))
                    if parq and table.primary_key:
                        df = pd.read_parquet(parq[0], columns=table.primary_key)
                        if len(df) > 0:
                            pk_dup_ratio = round(
                                (len(df) - len(df.drop_duplicates())) / len(df), 4
                            )
                except Exception as exc:
                    # Non-fatal: some files are empty or unreadable
                    pk_dup_ratio = -1  # special marker
                row["pk_duplicate_ratio"] = pk_dup_ratio

            # ── health scoring ──
            score = 100.0
            if missing_cols:
                score -= len(missing_cols) * 5
            if extra_cols:
                score -= len(extra_cols) * 3
            if dtypes_issues:
                score -= len(dtypes_issues) * 3
            if isinstance(pk_dup_ratio, float) and pk_dup_ratio > 0:
                score -= 15
            if not row["partition_col_in_file"]:
                score -= 10
            if (
                isinstance(row["partition_consistency_score"], (int, float))
                and row["partition_consistency_score"] < 100
            ):
                score -= 20

            score = max(0, min(100, score))
            row["health_score"] = round(score, 1)
            if score >= 80:
                row["health_status"] = "healthy"
            elif score >= 50:
                row["health_status"] = "warn"
            else:
                row["health_status"] = "bad"

        except Exception as exc:
            row["error"] = str(exc)
            row["health_score"] = 0
            row["health_status"] = "bad"

        rows.append(row)

        if (idx + 1) % 10 == 0:
            elapsed = time.time() - t0
            print(
                f"[progress] {idx + 1}/{total} tables done ({elapsed:.1f}s)",
                file=sys.stderr,
            )

    # ── write CSV ──
    fieldnames = [
        "table",
        "storage_layer",
        "partitions",
        "total_files",
        "size_mb",
        "expected_cols",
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
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # ── write JSONL drifts ──
    with open(JSONL_PATH, "w") as f:
        f.writelines(
            json.dumps(rec, ensure_ascii=False) + "\n" for rec in drift_records
        )

    # ── write report.md ──
    _write_report(rows, drift_records, total, time.time() - t0)

    print(
        f"\nDone. {len(rows)} tables, {len(drift_records)} drift events.",
        file=sys.stderr,
    )
    print(f"CSV:   {CSV_PATH}", file=sys.stderr)
    print(f"JSONL: {JSONL_PATH}", file=sys.stderr)
    print(f"MD:    {MD_PATH}", file=sys.stderr)


def _write_report(
    rows: list[dict], drift_records: list[dict], total: int, elapsed: float
):
    healthy = [r for r in rows if r["health_status"] == "healthy"]
    warns = [r for r in rows if r["health_status"] == "warn"]
    bads = [r for r in rows if r["health_status"] == "bad"]

    # Layer stats
    from collections import Counter

    layer_count = Counter(r["storage_layer"] for r in rows)
    layer_healthy = Counter(r["storage_layer"] for r in healthy)
    layer_warn = Counter(r["storage_layer"] for r in warns)
    layer_bad = Counter(r["storage_layer"] for r in bads)

    lines = []
    lines.append("# Data Quality Audit — Phase 1: Full Inventory\n")
    lines.append(f"- **Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- **Duration**: {elapsed:.1f}s")
    lines.append(f"- **Registered tables**: {total}")
    lines.append(
        f"- **Tables with data**: {len(rows) - sum(1 for r in rows if r.get('error'))}"
    )
    lines.append(
        f"- **Tables not found**: {sum(1 for r in rows if r.get('error') == 'directory_not_found')}"
    )
    lines.append(f"- **Total drift events**: {len(drift_records)}\n")

    lines.append("## Health Distribution\n")
    lines.append("| Status | Count | % |")
    lines.append("|--------|------:|---:|")
    lines.append(
        f"| 🟢 healthy (≥80) | {len(healthy)} | {len(healthy) / total * 100:.1f}% |"
    )
    lines.append(
        f"| 🟡 warn (50-79)  | {len(warns)} | {len(warns) / total * 100:.1f}% |"
    )
    lines.append(
        f"| 🔴 bad (<50)    | {len(bads)} | {len(bads) / total * 100:.1f}% |\n"
    )

    lines.append("## Tables with health < 80\n")
    problem_tables = sorted(bads + warns, key=lambda r: r["health_score"])
    if not problem_tables:
        lines.append("_None._\n")
    else:
        lines.append("| Table | Layer | Score | Status | Root Cause |")
        lines.append("|-------|-------|:-----:|:------:|------------|")
        for r in problem_tables:
            cause_parts = []
            if r.get("error"):
                cause_parts.append(f"error={r['error']}")
            if r.get("first_bad_partition"):
                cause_parts.append(f"drift@{r['first_bad_partition']}")
            if r.get("missing_cols"):
                cause_parts.append(f"missing_cols={len(r['missing_cols'])}")
            if r.get("extra_cols"):
                cause_parts.append(f"extra_cols={len(r['extra_cols'])}")
            if (
                isinstance(r.get("pk_duplicate_ratio"), float)
                and r["pk_duplicate_ratio"] > 0
            ):
                cause_parts.append(f"pk_dup={r['pk_duplicate_ratio']:.2%}")
            if not r.get("partition_col_in_file"):
                cause_parts.append("partition_col_missing")
            cause = "; ".join(cause_parts) if cause_parts else "unknown"
            icon = "🔴" if r["health_status"] == "bad" else "🟡"
            lines.append(
                f"| {icon} {r['table']} | {r['storage_layer']} | {r['health_score']} | {r['health_status']} | {cause} |"
            )

    lines.append("\n## By Storage Layer\n")
    layers_sorted = sorted(layer_count.keys())
    lines.append("| Layer | Total | Healthy | Warn | Bad |")
    lines.append("|-------|:-----:|:-------:|:----:|:---:|")
    for ly in layers_sorted:
        lines.append(
            f"| {ly} | {layer_count[ly]} | {layer_healthy[ly]} | {layer_warn[ly]} | {layer_bad[ly]} |"
        )

    lines.append("\n## Drift Summary\n")
    if not drift_records:
        lines.append("_No column drifts detected._\n")
    else:
        by_table = Counter(r["table"] for r in drift_records)
        lines.append("| Table | Drift Events | Types |")
        lines.append("|-------|:------------:|-------|")
        for tble, cnt in sorted(by_table.items()):
            types = set(r["type"] for r in drift_records if r["table"] == tble)
            lines.append(f"| {tble} | {cnt} | {', '.join(sorted(types))} |")

    lines.append("\n## Score Distribution\n")
    bins = [(0, 10), (10, 30), (30, 50), (50, 70), (70, 80), (80, 90), (90, 100)]
    lines.append("| Range | Count |")
    lines.append("|-------|:-----:|")
    for lo, hi in bins:
        cnt = sum(
            1
            for r in rows
            if isinstance(r.get("health_score"), (int, float))
            and lo <= r["health_score"] < hi
        )
        lines.append(f"| [{lo}, {hi}) | {cnt} |")

    with open(MD_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    run()
