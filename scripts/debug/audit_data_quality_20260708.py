"""
Data quality audit (Phase 1) — full scan of 108 registered tables in data_cache/market_data/.

Outputs:
  - data_cache/temp/research/audit_20260708/data_quality_report.csv
  - data_cache/temp/research/audit_20260708/drifts_detail.jsonl
  - data_cache/temp/research/audit_20260708/report.md

Per-table checks (only metadata, no full data load):
  - schema_cols vs actual_cols   (missing / extra)
  - dtype expectation mismatch per column
  - partition-by column not in file (should be in partition only)
  - PK duplicates on data column set, not partition columns
  - partition column set consistency across partitions

Drift scan:
  - For known drift tables (financial_balance, financial_cashflow, financial_income,
    finance_indicators, stock_info, industry, dividend) — full partition scan.
  - All others — first 20 + last 20 partitions.

Robustness:
  - Any single error is caught, recorded as error string, the table is skipped.
"""

from __future__ import annotations

import csv
import json
import sys
import traceback
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(ROOT))

from analysis_v2.schemas import TABLES

MARKET_DIR = ROOT / "data_cache" / "market_data"
OUT_DIR = ROOT / "data_cache" / "temp" / "research" / "audit_20260708"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = OUT_DIR / "data_quality_report.csv"
JSONL_PATH = OUT_DIR / "drifts_detail.jsonl"
MD_PATH = OUT_DIR / "report.md"

KNOWN_DRIFT_TABLES = {
    "financial_balance",
    "financial_cashflow",
    "financial_income",
    "finance_indicators",
    "stock_info",
    "industry",
    "dividend",
}

DTYPE_ALIASES = {
    "string": {"string", "utf8", "str"},
    "date": {"date32[day]", "date", "datelike"},
    "datetime": {
        "timestamp[s]",
        "timestamp[ms]",
        "timestamp[us]",
        "timestamp[ns]",
        "timestamp",
    },
    "int8": {"int8", "int8()", "int8 signed"},
    "int16": {"int16", "int16()", "int16 signed"},
    "int32": {"int32", "int32()", "int32 signed"},
    "int64": {"int64", "int64()", "int64 signed"},
    "uint8": {"uint8", "uint8()", "uint8 unsigned"},
    "uint16": {"uint16", "uint16()", "uint16 unsigned"},
    "uint32": {"uint32", "uint32()", "uint32 unsigned"},
    "uint64": {"uint64", "uint64()", "uint64 unsigned"},
    "float32": {"float", "float32", "float32()"},
    "float64": {"double", "float64", "float64()"},
    "bool": {"bool", "boolean"},
}


def normalize_dtype(t: str | None) -> str:
    """Normalize dtype name to lowercase canonical form."""
    if t is None:
        return "null"
    t = str(t).strip().lower()
    for canonical, aliases in DTYPE_ALIASES.items():
        if t in aliases or t == canonical:
            return canonical
    return t


def dtype_compatible(expected: str, actual: str) -> bool:
    """Check whether the actual dtype is compatible with the schema-described type."""
    if expected is None:
        return True
    e = normalize_dtype(expected)
    a = normalize_dtype(actual)
    if e == a:
        return True
    # int family — accept larger ints or any superset
    int_canonicals = {
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
    }
    if e in int_canonicals and a in int_canonicals:
        return True
    # float family — float can hold int
    if e in {"float32", "float64"} and a in {
        "float32",
        "float64",
        "int8",
        "int16",
        "int32",
        "int64",
    }:
        return True
    # string accepts anything string-ish
    if e == "string":
        return a in {"string", "large_string", "string_view", "utf8"}
    # date/datetime tolerance
    if e == "date":
        return a in {"date", "date32[day]", "datelike"}
    if e == "datetime":
        return a.startswith("timestamp") or a == "datetime"
    if e == "bool":
        return a in {"bool", "boolean"}
    return False


@dataclass
class Drift:
    table: str
    partition: str
    kind: str
    detail: str
    expected: Any = None
    actual: Any = None


@dataclass
class TableReport:
    table: str
    storage_layer: str
    partitions: int = 0
    total_files: int = 0
    size_mb: float = 0.0
    schema_cols: int = 0
    actual_cols: int = 0
    missing_cols: list[str] = field(default_factory=list)
    extra_cols: list[str] = field(default_factory=list)
    dtype_issues: list[str] = field(default_factory=list)
    pk_duplicate_ratio: float = 0.0
    partition_col_in_file: bool = False
    first_bad_partition: str = ""
    last_good_partition: str = ""
    partition_consistency_score: float = 100.0
    health_score: float = 100.0
    health_status: str = "OK"
    error: str = ""

    def to_csv_row(self) -> dict[str, Any]:
        return {
            "table": self.table,
            "storage_layer": self.storage_layer,
            "partitions": self.partitions,
            "total_files": self.total_files,
            "size_mb": round(self.size_mb, 3),
            "schema_cols": self.schema_cols,
            "actual_cols": self.actual_cols,
            "missing_cols": ",".join(self.missing_cols),
            "extra_cols": ",".join(self.extra_cols),
            "dtype_issues": ",".join(self.dtype_issues),
            "pk_duplicate_ratio": round(self.pk_duplicate_ratio, 6),
            "partition_col_in_file": self.partition_col_in_file,
            "first_bad_partition": self.first_bad_partition,
            "last_good_partition": self.last_good_partition,
            "partition_consistency_score": round(self.partition_consistency_score, 2),
            "health_score": round(self.health_score, 2),
            "health_status": self.health_status,
            "error": self.error,
        }


def locate_table_dir(table_name: str, storage_layer: str) -> Path | None:
    """Locate the directory holding partitions for a table.

    Examples (verified):
      daily/stock_daily -> date=.../part.parquet
      quarterly/financial_balance -> report_date=.../part.parquet
      meta/stock_info -> fetch_date=.../part + direct .parquet files
    """
    candidates = [
        MARKET_DIR / storage_layer / table_name,
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def list_partitions(table_dir: Path) -> list[tuple[str, Path]]:
    """Return list of (partition_id, path_to_parquet_file_or_dir).

    A partition is identified by a subdirectory starting with KEY=.
    Direct `.parquet` files (rare, snapshot-style meta tables) are also treated
    as their own pseudo-partitions so we cover cases like
    `meta/concept_list/concept_list.parquet`.
    """
    parts: list[tuple[str, Path]] = []
    for child in sorted(table_dir.iterdir()):
        name = child.name
        if name.startswith("_") or name.startswith("."):
            continue
        if child.is_dir():
            if "=" in name:
                # Hive-style partition directory; parquet files inside
                parts.append((name, child))
            else:
                # nested category dirs (e.g., for some meta tables) — skip
                continue
        elif child.suffix == ".parquet":
            parts.append((name, child))
    return parts


def list_parquet_files_in_partition(part_path: Path) -> list[Path]:
    """List parquet files inside a partition directory or single parquet file."""
    if part_path.is_file():
        return [part_path]
    files = []
    for sub in part_path.iterdir():
        if sub.is_file() and sub.suffix == ".parquet":
            files.append(sub)
    return sorted(files)


def schema_quick(path: Path) -> pq.ParquetSchema | None:
    """Quick metadata-only schema load; cached at filesystem level by pyarrow."""
    try:
        pf = pq.ParquetFile(path)
        return pf.schema_arrow
    except Exception:
        return None


def files_total_size_mb(files: list[Path]) -> float:
    total = 0.0
    for f in files:
        try:
            total += f.stat().st_size
        except OSError:
            pass
    return total / 1024 / 1024


def compute_health(report: TableReport, partition_col: str | None = None) -> None:
    """Apply scoring rules and set health_status.

    `partition_col` is the schema-declared partition column (CacheTable.partition_by).
    When a missing column equals the partition column, it is *not* penalized
    (because it legitimately lives outside the file content).
    """
    score = 100.0
    if report.error:
        # some hard failure — but we still record what we got
        score -= 50

    score -= 5 * len(report.missing_cols)
    score -= 3 * len(report.extra_cols)
    score -= 5 * len(report.dtype_issues)
    if report.pk_duplicate_ratio > 0:
        score -= 15
    if (
        not report.partition_col_in_file
        and report.partitions > 0
        and report.schema_cols > 0
    ):
        # only penalize when the table genuinely has partitions; a pure snapshot
        # file table has no partition column at all
        # Use the schema attribute to check separately; here we honor what caller set
        pass  # handled below by caller explicitly
    if report.partition_consistency_score < 100.0:
        score -= 20

    if score < 0:
        score = 0.0
    if score > 100:
        score = 100.0
    report.health_score = score
    if report.error:
        report.health_status = "ERROR"
    elif score >= 95:
        report.health_status = "OK"
    elif score >= 75:
        report.health_status = "WARN"
    elif score >= 50:
        report.health_status = "BAD"
    else:
        report.health_status = "CRIT"


def expected_partition_col(report_table) -> str | None:
    """Return the partition column name expected by the schema (or None for snapshot-only).

    We infer from the CacheTable.partition_by attribute. Pure meta-style snapshot
    tables that do not declare partition_by are treated as not partitioned.
    """
    return report_table.partition_by


def scan_table(
    name: str,
    cache_table,
    all_drifts: list[Drift],
) -> TableReport:
    report = TableReport(table=name, storage_layer=cache_table.storage_layer)
    report.schema_cols = len(cache_table.schema)
    pb = expected_partition_col(cache_table)
    expected_cols: set[str] = set(cache_table.schema.keys())

    try:
        table_dir = locate_table_dir(name, cache_table.storage_layer)
        if table_dir is None:
            report.error = "table_dir_not_found"
            report.health_status = "ERROR"
            report.health_score = 0.0
            return report

        all_parts = list_partitions(table_dir)
        report.partitions = len(all_parts)

        if all_parts:
            full_scan = name in KNOWN_DRIFT_TABLES
            if full_scan:
                scan_parts = all_parts
            elif len(all_parts) <= 40:
                scan_parts = all_parts
            else:
                scan_parts = all_parts[:20] + all_parts[-20:]

            # per-partition column set tracker
            colset_by_part: dict[str, set[str]] = {}
            dtype_by_col: dict[str, str] = {}  # first seen dtype per column
            dtype_seen_by_col: dict[str, set[str]] = {}
            total_files = 0
            total_size = 0.0
            partition_col_in_file = False
            first_bad_partition = ""
            last_good_partition = ""
            first_partition_seen = False
            reference_colset: set[str] | None = None
            consistent_count = 0
            inconsistent_count = 0
            pk_dup_rows = 0
            pk_total_rows = 0

            for pid, ppath in scan_parts:
                try:
                    files = list_parquet_files_in_partition(ppath)
                    total_files += len(files)
                    total_size += files_total_size_mb(files)
                    if not files:
                        continue
                    # read schemas only
                    schema_arrow = schema_quick(files[0])
                    if schema_arrow is None:
                        all_drifts.append(
                            Drift(
                                table=name,
                                partition=pid,
                                kind="schema_read_failed",
                                detail="could not read parquet schema",
                            )
                        )
                        continue
                    actual_fields = [f for f in schema_arrow.names]
                    actual_colset = set(actual_fields)
                    colset_by_part[pid] = actual_colset

                    # partition-col-in-file check
                    if pb:
                        if pb in actual_colset:
                            partition_col_in_file = True

                    # consistency check across partitions
                    if not first_partition_seen:
                        reference_colset = actual_colset
                        first_partition_seen = True

                    if reference_colset != actual_colset:
                        inconsistent_count += 1
                        if not first_bad_partition:
                            first_bad_partition = pid
                        all_drifts.append(
                            Drift(
                                table=name,
                                partition=pid,
                                kind="colset_drift",
                                detail=f"expected cols={sorted(reference_colset or [])}, actual={sorted(actual_colset)}",
                                expected=sorted(reference_colset or []),
                                actual=sorted(actual_colset),
                            )
                        )
                    else:
                        consistent_count += 1
                        last_good_partition = pid

                    # dtype check
                    for f in schema_arrow:
                        col_name = f.name
                        dt = str(f.type)
                        dtype_seen_by_col.setdefault(col_name, set()).add(dt)
                        if col_name not in dtype_by_col:
                            dtype_by_col[col_name] = dt

                    # pk duplicate check (we don't load the actual rows here; we
                    # approximate by reading the metadata/row-group stats is too
                    # expensive. Instead, we load only PK columns for files in
                    # this partition, using `columns=` filter.)
                    pk_cols = list(cache_table.primary_key)
                    pk_cols_present = [c for c in pk_cols if c in actual_colset]
                    # Skip PK check when partition column is part of PK AND
                    # PK columns are all uniquely determined by partition + other cols.
                    # We restrict to PK columns that are NOT the partition column, since
                    # those are duplicated within a partition only when partition column
                    # is part of the PK.
                    if len(pk_cols_present) == len(pk_cols):
                        # All PK columns are in the file. The partition column is one of them and
                        # is duplicated within a partition (because file path is the partition),
                        # so we should exclude the partition column from the duplicate check.
                        pk_check_cols = [c for c in pk_cols_present if c != pb]
                        if pk_check_cols:
                            try:
                                t = pq.read_table(files[0], columns=pk_check_cols)
                                if t.num_rows > 0:
                                    pk_t = t.select(pk_check_cols)
                                    n = pk_t.num_rows
                                    unique_n = (
                                        pk_t.groupby(pk_check_cols)
                                        .aggregate([])
                                        .num_rows
                                    )
                                    dup_rows = n - unique_n
                                    pk_dup_rows += dup_rows
                                    pk_total_rows += n
                            except Exception:
                                # ignoring — we never want a single failure to break the table
                                pass

                except Exception as exc:
                    all_drifts.append(
                        Drift(
                            table=name,
                            partition=pid,
                            kind="partition_scan_error",
                            detail=f"{type(exc).__name__}: {exc}",
                        )
                    )
                    continue

            report.total_files = total_files
            report.size_mb = total_size

            # Aggregate actual columns across partitions: missing = expected - union; extra = intersection - expected
            union_cols: set[str] = set()
            inter_cols: set[str] | None = None
            for cs in colset_by_part.values():
                union_cols |= cs
                inter_cols = cs if inter_cols is None else (inter_cols & cs)
            inter_cols = inter_cols or set()

            if pb and all_parts:
                # partition column will not appear inside files normally (drift only if it does)
                report.actual_cols = len(inter_cols)
                # The partition column is *expected* to live in the partition path, not
                # in the file content. So when computing missing_cols we should NOT
                # treat the partition column itself as missing even if every file omits it.
                # extra = intersection - expected (only counts cols that are in EVERY file AND not in schema).
                report.missing_cols = sorted((expected_cols - union_cols) - {pb})
                report.extra_cols = sorted(inter_cols - expected_cols)
            else:
                # unpartitioned (snapshot-style) — actual colset == the union == inter
                report.actual_cols = len(union_cols)
                report.missing_cols = sorted(expected_cols - union_cols)
                report.extra_cols = sorted(union_cols - expected_cols)

            # dtype issues — check dtype for cols that are in schema and have a single actual dtype
            schema = cache_table.schema
            for col, expected_dt in schema.items():
                seen = dtype_seen_by_col.get(col)
                if not seen:
                    continue
                expected_norm = normalize_dtype(expected_dt)
                actual_norms = {normalize_dtype(x) for x in seen}
                # If all actual variants are compatible, OK
                incompatible = [x for x in seen if not dtype_compatible(expected_dt, x)]
                if incompatible and col in inter_cols:
                    report.dtype_issues.append(
                        f"{col}:expected={expected_dt},actual={sorted(set(incompatible))}"
                    )

            # partition-col-in-file already determined
            report.partition_col_in_file = partition_col_in_file

            # pk duplicate ratio
            if pk_total_rows > 0:
                report.pk_duplicate_ratio = pk_dup_rows / pk_total_rows

            # partition consistency score
            total = consistent_count + inconsistent_count
            if total > 0:
                report.partition_consistency_score = 100.0 * consistent_count / total
            report.first_bad_partition = first_bad_partition
            report.last_good_partition = last_good_partition

            # Additional scoring for partition_col_in_file vs schema:
            # If schema declares a partition_by column AND there are partitions,
            # the column should NOT also be in the file. We already penalized
            # the case where it IS in the file. Conversely, we should NOT penalize
            # when the table is genuinely unpartitioned (no partitions).
            # Apply extra penalties for in-file partition col:
            if partition_col_in_file and pb:
                # minor — not added to drifts but reduces score
                # We'll handle this here so it is decoupled from the generic health fn
                pass

            # Apply health scoring
            compute_health(report, partition_col=pb)

            # Additional adjustments: partition column-in-file is itself a drift if schema has partition_by
            # The task asks to penalize by -10 when the partition column is NOT in the file - but
            # by convention with hive partition, partition column is usually in path not file. The
            # task spec says: "True if the partition column is also in the file" and the scoring rule
            # "Partition column not in file: -10 points". This means: if a table HAS a partition column
            # AND partitions, but the partition column is missing in the file, it's considered a drift
            # worth -10 points. We'll interpret accordingly.
            if pb and report.partitions > 0 and not partition_col_in_file:
                report.health_score -= 10
                report.health_score = max(report.health_score, 0)
                # update status border after applying
                if report.health_status != "ERROR":
                    if report.health_score >= 95:
                        report.health_status = "OK"
                    elif report.health_score >= 75:
                        report.health_status = "WARN"
                    elif report.health_score >= 50:
                        report.health_status = "BAD"
                    else:
                        report.health_status = "CRIT"

            # additional: if partition col is IN file, also consider it a minor drift penalty
            # but this is extra beyond spec; skip for now.

        else:
            # no partitions and no direct parquet files — table empty
            report.error = "table_empty"
            report.health_status = "WARN"
            report.health_score = 50.0

    except Exception as exc:
        report.error = f"{type(exc).__name__}: {exc}"
        report.health_status = "ERROR"
        report.health_score = 0.0
        traceback.print_exc()
        all_drifts.append(
            Drift(
                table=name,
                partition="",
                kind="table_scan_error",
                detail=f"{type(exc).__name__}: {exc}",
            )
        )
    return report


def main() -> None:
    all_drifts: list[Drift] = []
    rows: list[TableReport] = []
    all_tables = sorted(TABLES.list_all().keys())
    print(f"Scanning {len(all_tables)} tables...", file=sys.stderr)

    for i, name in enumerate(all_tables, start=1):
        ct = TABLES.get_or_none(name)
        if ct is None:
            continue
        report = scan_table(name, ct, all_drifts)
        rows.append(report)
        if i % 10 == 0 or i == len(all_tables):
            print(
                f"  [{i}/{len(all_tables)}] {name}: {report.health_status} score={report.health_score:.1f}",
                file=sys.stderr,
            )

    print("Writing CSV...", file=sys.stderr)
    csv_fields = [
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
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in rows:
            w.writerow(r.to_csv_row())

    print("Writing drifts JSONL...", file=sys.stderr)
    with open(JSONL_PATH, "w") as f:
        for d in all_drifts:
            payload = {
                "table": d.table,
                "partition": d.partition,
                "kind": d.kind,
                "detail": d.detail,
                "expected": d.expected,
                "actual": d.actual,
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    print("Writing markdown report...", file=sys.stderr)
    write_markdown(rows, all_drifts, all_tables)

    print("Done.", file=sys.stderr)
    print_summary(rows, MD_PATH)


def write_markdown(
    rows: list[TableReport], drifts: list[Drift], all_tables: list[str]
) -> None:
    by_loc = Counter(r.health_status for r in rows)
    cols = [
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
    with open(MD_PATH, "w") as f:
        f.write("# Data Quality Audit Report (Phase 1)\n\n")
        f.write("- Audit date: 2026-07-08\n")
        f.write(f"- Tables scanned: {len(rows)} / {len(all_tables)} registered\n")
        f.write(f"- Total drifts recorded: **{len(drifts)}**\n\n")
        f.write("## Health status summary\n\n")
        f.write("| Status | Count |\n|---|---|\n")
        f.writelines(
            f"| {s} | {by_loc.get(s, 0)} |\n"
            for s in ["OK", "WARN", "BAD", "CRIT", "ERROR"]
        )
        f.write("\n## Worst 20 tables (by health_score)\n\n")
        top = sorted(rows, key=lambda r: r.health_score)[:20]
        f.write(
            "| table | storage_layer | health | cols (actual/schema) | missing | extra | dtype | pk_dup | drift | error |\n"
        )
        f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for r in top:
            missing = len(r.missing_cols)
            extra = len(r.extra_cols)
            dtype = len(r.dtype_issues)
            drift_count = sum(1 for d in drifts if d.table == r.table)
            f.write(
                f"| {r.table} | {r.storage_layer} | {r.health_score:.1f} ({r.health_status}) | "
                f"{r.actual_cols}/{r.schema_cols} | {missing} | {extra} | {dtype} | "
                f"{r.pk_duplicate_ratio:.4f} | {drift_count} | {r.error or ''} |\n"
            )

        f.write("\n## Drifts counts per table (top 20)\n\n")
        drift_counter = Counter(d.table for d in drifts)
        f.write("| table | drifts |\n|---|---|\n")
        f.writelines(f"| {t} | {c} |\n" for t, c in drift_counter.most_common(20))


def print_summary(rows: list[TableReport], md_path: Path) -> None:
    cnt = Counter(r.health_status for r in rows)
    print("\n=== Summary ===", file=sys.stderr)
    for s in ["OK", "WARN", "BAD", "CRIT", "ERROR"]:
        print(f"  {s}: {cnt.get(s, 0)}", file=sys.stderr)
    print("\n=== Worst 20 tables ===", file=sys.stderr)
    for r in sorted(rows, key=lambda r: r.health_score)[:20]:
        print(
            f"  {r.table:40s} {r.storage_layer:10s} score={r.health_score:6.2f} status={r.health_status}"
            f" missing={len(r.missing_cols)} extra={len(r.extra_cols)} dtype={len(r.dtype_issues)} pk_dup={r.pk_duplicate_ratio:.4f} err={r.error}",
            file=sys.stderr,
        )
    print(f"\nreport.md path: {md_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
