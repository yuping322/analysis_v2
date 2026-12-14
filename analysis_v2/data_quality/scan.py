"""Null-rate scanning for all market data tables.

Usage:
    python -m analysis_v2.data_quality.scan
    python -m analysis_v2.data_quality.scan --table stock_daily
    python -m analysis_v2.data_quality.scan --table stock_daily --latest-only
    python -m analysis_v2.data_quality.scan --table financial_income --json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import TYPE_CHECKING, Any

import duckdb

from analysis_v2.core.config import MARKET_DATA_DIR

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

DAILY_DIR = MARKET_DATA_DIR / "daily"
EVENT_DIR = MARKET_DATA_DIR / "event"
QUARTERLY_DIR = MARKET_DATA_DIR / "quarterly"
META_DIR = MARKET_DATA_DIR / "meta"

_LAYER_DIRS: dict[str, Path] = {
    "daily": DAILY_DIR,
    "event": EVENT_DIR,
    "quarterly": QUARTERLY_DIR,
    "meta": META_DIR,
}


def _discover_tables() -> list[tuple[str, str]]:
    """Return [(layer, table_name), ...] for all tables found on disk."""
    tables: list[tuple[str, str]] = []
    for layer, dir_path in _LAYER_DIRS.items():
        if not dir_path.exists():
            continue
        tables.extend(
            (layer, entry.name)
            for entry in dir_path.iterdir()
            if entry.is_dir() and not entry.name.startswith("_")
        )
    return sorted(set(tables))


def _partition_col(table_path: Path) -> str | None:
    for d in table_path.iterdir():
        if d.is_dir() and "=" in d.name:
            return d.name.split("=", 1)[0]
    return None


def _list_partition_values(table_path: Path) -> list[str]:
    return sorted(
        d.name.split("=", 1)[1]
        for d in table_path.iterdir()
        if d.is_dir() and "=" in d.name
    )


def _latest_partition_value(table_path: Path) -> str | None:
    parts = _list_partition_values(table_path)
    return parts[-1] if parts else None


def _collect_parquet_files(
    table_path: Path, partition_value: str | None = None
) -> list[Path]:
    """Collect all .parquet files under table_path, optionally filtered to one partition."""
    if partition_value:
        part_col = _partition_col(table_path)
        if not part_col:
            return []
        part_dir = table_path / f"{part_col}={partition_value}"
        if not part_dir.exists():
            return []
        return sorted(p for p in part_dir.glob("*.parquet") if p.name != ".gitkeep")
    return sorted(p for p in table_path.rglob("*.parquet") if p.name != ".gitkeep")


def _quote_ident(s: str) -> str:
    """DuckDB SQL double-quoted identifier escaping."""
    return s.replace('"', '""')


def _sql_str(s: str) -> str:
    """DuckDB SQL single-quoted string literal escaping."""
    return "'" + s.replace("'", "''") + "'"


def _resolve_target_files(
    table_name: str, layer: str, latest_only: bool
) -> tuple[list[Path], str | None, str | None]:
    """Return (files, partition_value, error_code)."""
    layer_dir = _LAYER_DIRS.get(layer)
    if layer_dir is None:
        return [], None, f"unknown_layer:{layer}"
    base_path = layer_dir / table_name
    if not base_path.exists():
        return [], None, "path_not_found"

    partition_col = _partition_col(base_path)
    partition_value: str | None = None

    if latest_only and partition_col:
        partition_value = _latest_partition_value(base_path)
        if not partition_value:
            return [], None, "no_partitions"
    elif latest_only and not partition_col:
        return [], None, "not_partitioned"

    files = _collect_parquet_files(base_path, partition_value)
    if not files:
        return [], partition_value, "no_files"
    return files, partition_value, None


def scan_table(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    layer: str,
    latest_only: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    """Return null-rate report for a single table. verbose=True 额外打印文本报告。"""
    result = _scan_table_impl(con, table_name, layer, latest_only)
    if verbose:
        _print_scan_result(result)
    return result


def _scan_table_impl(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    layer: str,
    latest_only: bool = False,
) -> dict[str, Any]:
    files, partition_value, err = _resolve_target_files(table_name, layer, latest_only)
    if err is not None:
        return {"table": table_name, "layer": layer, "error": err}

    file_list = [str(p.resolve()) for p in files]
    try:
        cols_df = con.execute(
            "SELECT column_name FROM (DESCRIBE SELECT * FROM read_parquet(?, union_by_name=true)) ORDER BY column_name",
            [file_list],
        ).fetchdf()
    except Exception as e:
        return {"table": table_name, "layer": layer, "error": str(e)}

    col_names: list[str] = cols_df["column_name"].tolist()

    try:
        total_row = con.execute(
            "SELECT count(*) FROM read_parquet(?, union_by_name=true)",
            [file_list],
        ).fetchone()
        total = int(total_row[0]) if total_row is not None else 0
    except Exception as e:
        return {"table": table_name, "layer": layer, "error": f"count_query: {e}"}

    if total == 0 or not col_names:
        return {
            "table": table_name,
            "layer": layer,
            "partition": partition_value or "all",
            "rows": total,
            "columns": {},
        }

    null_checks = ", ".join(
        f'SUM(CASE WHEN "{_quote_ident(c)}" IS NULL THEN 1 ELSE 0 END) AS "{_quote_ident(c)}_null"'
        for c in col_names
    )
    null_sql = (
        f"SELECT {null_checks} FROM read_parquet(?, union_by_name=true)"  # noqa: S608
    )
    null_err: str | None = None
    null_row = None
    try:
        null_row = con.execute(null_sql, [file_list]).fetchone()
        if null_row is None:
            null_err = "null_query_empty_result"
    except Exception as e:
        null_err = f"null_query: {e}"
    if null_err is not None or null_row is None:
        return {"table": table_name, "layer": layer, "error": null_err or "null_query_empty_result"}

    columns: dict[str, dict[str, Any]] = {}
    for c, n in zip(col_names, null_row, strict=False):
        n_int = int(n) if n is not None else 0
        pct = round(n_int / total * 100, 2) if total > 0 else 0.0
        columns[c] = {"null_count": n_int, "null_pct": pct}

    null_col_count = sum(1 for v in columns.values() if v["null_count"] > 0)
    schema_drift = _detect_schema_drift(con, files, col_names)

    result: dict[str, Any] = {
        "table": table_name,
        "layer": layer,
        "partition": partition_value or "all",
        "rows": total,
        "columns": columns,
        "summary": {
            "total_cols": len(col_names),
            "null_cols": null_col_count,
            "clean_cols": len(col_names) - null_col_count,
        },
    }
    if schema_drift:
        result["schema_drift"] = schema_drift
    return result


def _detect_schema_drift(
    con: duckdb.DuckDBPyConnection, files: list[Path], union_cols: list[str]
) -> dict[str, Any] | None:
    """Compare schemas across partitions; return drift info if differences found."""
    part_files: dict[str, list[Path]] = {}
    for f in files:
        part_files.setdefault(f.parent.name, []).append(f)

    if len(part_files) < 2:
        return None

    parts = sorted(part_files)
    sampled_parts = (
        parts if len(parts) <= 5 else parts[:2] + parts[-2:] + [parts[len(parts) // 2]]
    )
    schemas: dict[str, set[str]] = {}
    for p in sampled_parts:
        sample = part_files[p][0]
        try:
            df = con.execute(
                "SELECT column_name FROM (DESCRIBE SELECT * FROM read_parquet(?))",
                [str(sample.resolve())],
            ).fetchdf()
            schemas[p] = set(df["column_name"].tolist())
        except Exception as exc:
            logger.debug("Schema describe failed for %s: %s", sample, exc)
            continue

    if len(schemas) < 2:
        return None

    common = set.intersection(*schemas.values())
    drift_by_part = {
        p: {"extra_cols": sorted(cols - common)}
        for p, cols in schemas.items()
        if cols - common
    }

    if not drift_by_part:
        return None

    missing_from_union = set(union_cols) - common
    return {
        "partitions_compared": len(schemas),
        "common_cols": len(common),
        "drift": drift_by_part,
        "cols_missing_from_some_partitions": sorted(missing_from_union)
        if missing_from_union
        else None,
    }


def _print_scan_result(r: dict[str, Any]) -> None:
    """打印单个表的文本报告（scan_table(verbose=True) 用）。"""
    layer = r.get("layer", "")
    table = r.get("table", "")
    partition = r.get("partition", "all")
    rows = r.get("rows", 0)
    err = r.get("error")

    header = f"{'─' * 70}"
    if err:
        print(f"\n{header}")
        print(f"  {table} [{layer}] — ❌ {err}")
        print(header)
        return

    cols = r.get("columns", {})
    summary = r.get("summary", {})
    drift = r.get("schema_drift")

    print(f"\n{header}")
    print(f"  📊 {table} [{layer}]  partition={partition}  rows={rows:,}")
    print(
        f"  ✅ {summary.get('clean_cols', 0)}/{summary.get('total_cols', 0)} cols 0% null"
    )
    if drift:
        print(
            f"  ⚠️  Schema drift detected across {drift['partitions_compared']} partitions"
        )
        for part, info in drift.get("drift", {}).items():
            extra = info.get("extra_cols", [])
            if extra:
                print(f"      partition {part}: +{extra}")
        if drift.get("cols_missing_from_some_partitions"):
            print(
                f"      columns missing from some partitions: {drift['cols_missing_from_some_partitions']}"
            )
    print(header)

    if not cols:
        print("  (no columns)")
        return

    sorted_cols = sorted(cols.items(), key=lambda x: x[1]["null_pct"], reverse=True)
    print(f"  {'Column':<35} {'Nulls':>10} {'Null%':>8}  Bar")
    print(f"  {'-' * 35} {'-' * 10} {'-' * 8}  {'-' * 20}")

    for col_name, info in sorted_cols:
        n = info["null_count"]
        pct = info["null_pct"]
        filled = min(20, max(0, int(pct / 5)))
        bar = "█" * filled + "░" * (20 - filled)
        if n == 0:
            print(f"  {col_name:<35} {'-':>10} {'0.00%':>8}  {'░' * 20}")
        else:
            print(f"  {col_name:<35} {n:>10,} {pct:>7.2f}%  {bar}")


def _find_table_layer(table_name: str) -> str | None:
    for layer, layer_dir in _LAYER_DIRS.items():
        if (layer_dir / table_name).exists():
            return layer
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scan null rates across all market data tables."
    )
    parser.add_argument(
        "--table", type=str, default=None, help="Scan a specific table only"
    )
    parser.add_argument(
        "--latest-only", action="store_true", help="Only scan the latest partition"
    )
    parser.add_argument("--json", action="store_true", help="Output JSON format")
    parser.add_argument(
        "--layer",
        type=str,
        choices=list(_LAYER_DIRS.keys()),
        default=None,
        help="Filter by layer",
    )
    args = parser.parse_args()

    con = duckdb.connect(database=":memory:")
    try:
        if args.table:
            resolved_layer = args.layer or _find_table_layer(args.table)
            if resolved_layer is None:
                print(
                    f"Table '{args.table}' not found in {list(_LAYER_DIRS.keys())}",
                    file=sys.stderr,
                )
                return 1
            tables = [(resolved_layer, args.table)]
        else:
            tables = _discover_tables()

        if args.layer:
            tables = [(layer, t) for layer, t in tables if layer == args.layer]

        if not tables:
            print("No tables found.", file=sys.stderr)
            return 1

        results = [
            scan_table(
                con,
                table_name,
                layer,
                latest_only=args.latest_only,
                verbose=not args.json,
            )
            for layer, table_name in tables
        ]

        if args.json:
            print(json.dumps(results, indent=2, ensure_ascii=False))
    finally:
        con.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
