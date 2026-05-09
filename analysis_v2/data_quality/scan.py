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
from pathlib import Path
from typing import Any

import duckdb

from analysis_v2.core.config import MARKET_DATA_DIR

logger = logging.getLogger(__name__)

DAILY_DIR = MARKET_DATA_DIR / "daily"
QUARTERLY_DIR = MARKET_DATA_DIR / "quarterly"

ALL_TABLE_LOCATIONS = [
    ("daily", d.name) for d in DAILY_DIR.iterdir() if d.is_dir()
] + [
    ("quarterly", d.name) for d in QUARTERLY_DIR.iterdir() if d.is_dir()
]


def _discover_tables() -> list[tuple[str, str]]:
    """Return [(layer, table_name), ...] for all tables found on disk."""
    tables = []
    for layer, dir_path in [("daily", DAILY_DIR), ("quarterly", QUARTERLY_DIR)]:
        if not dir_path.exists():
            continue
        for entry in dir_path.iterdir():
            if entry.is_dir():
                tables.append((layer, entry.name))
    return sorted(set(tables))


def _partition_col(table_path: Path) -> str | None:
    for d in table_path.iterdir():
        if d.is_dir() and "=" in d.name:
            return d.name.split("=", 1)[0]
    return None


def _list_partition_values(table_path: Path) -> list[str]:
    parts = []
    for d in table_path.iterdir():
        if d.is_dir() and "=" in d.name:
            parts.append(d.name.split("=", 1)[1])
    return sorted(parts)


def _latest_partition_value(table_path: Path) -> str | None:
    parts = _list_partition_values(table_path)
    return parts[-1] if parts else None


def _collect_parquet_files(table_path: Path, partition_value: str | None = None) -> list[Path]:
    """Collect all .parquet files under table_path, optionally filtered to one partition."""
    if partition_value:
        part_dir = table_path / f"{_partition_col(table_path)}={partition_value}"
        if not part_dir.exists():
            return []
        return sorted(p for p in part_dir.glob("*.parquet") if p.name != ".gitkeep")
    files = []
    for p in table_path.rglob("*.parquet"):
        if p.parent.name.startswith("=") or p.name != "data.parquet":
            files.append(p)
    return sorted(files)


def _quote(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def scan_table(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    layer: str,
    latest_only: bool = False,
) -> dict[str, Any]:
    """Return null-rate report for a single table."""
    base_path = (QUARTERLY_DIR if layer == "quarterly" else DAILY_DIR) / table_name

    if not base_path.exists():
        return {"table": table_name, "layer": layer, "error": "path_not_found"}

    partition_col = _partition_col(base_path)
    partition_value: str | None = None

    if latest_only and partition_col:
        partition_value = _latest_partition_value(base_path)
        if not partition_value:
            return {"table": table_name, "layer": layer, "error": "no_partitions"}
    elif latest_only and not partition_col:
        return {"table": table_name, "layer": layer, "error": "not_partitioned"}

    files = _collect_parquet_files(base_path, partition_value)
    if not files:
        return {"table": table_name, "layer": layer, "error": "no_files"}

    paths_str = ", ".join(f"'{p.resolve()}'" for p in files)
    sql = f"SELECT * FROM read_parquet([{paths_str}], union_by_name=true)"

    try:
        cols_df = con.execute(f"SELECT column_name FROM (DESCRIBE {sql}) ORDER BY column_name").fetchdf()
    except Exception as e:
        return {"table": table_name, "layer": layer, "error": str(e)}

    col_names = cols_df["column_name"].tolist()

    try:
        total_df = con.execute(f"SELECT count(*) as _cnt FROM {sql}").fetchdf()
        total = int(total_df["_cnt"].iloc[0])
    except Exception:
        total = 0

    if total == 0:
        return {
            "table": table_name,
            "layer": layer,
            "partition": partition_value or "all",
            "rows": 0,
            "columns": {},
        }

    null_checks = ", ".join(
        f'SUM(CASE WHEN "{_quote(c)}" IS NULL THEN 1 ELSE 0 END) AS "{_quote(c)}_null"'
        for c in col_names
    )
    null_sql = f"SELECT {null_checks} FROM {sql}"
    try:
        null_row = con.execute(null_sql).fetchone()
    except Exception as e:
        return {"table": table_name, "layer": layer, "error": f"null_query: {e}"}

    columns = {}
    for c, n in zip(col_names, null_row):
        pct = round(n / total * 100, 2) if total > 0 else 0.0
        columns[c] = {"null_count": int(n), "null_pct": pct}

    null_col_count = sum(1 for c, v in columns.items() if v["null_count"] > 0)

    return {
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


def print_report(results: list[dict[str, Any]], json_output: bool = False) -> None:
    if json_output:
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return

    for r in results:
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
            continue

        cols = r.get("columns", {})
        summary = r.get("summary", {})
        total = rows

        print(f"\n{header}")
        print(f"  📊 {table} [{layer}]  partition={partition}  rows={total:,}")
        print(f"  ✅ {summary.get('clean_cols', 0)}/{summary.get('total_cols', 0)} cols 0% null")
        print(header)

        if not cols:
            print("  (no columns)")
            continue

        sorted_cols = sorted(cols.items(), key=lambda x: x[1]["null_pct"], reverse=True)
        print(f"  {'Column':<35} {'Nulls':>10} {'Null%':>8}  Bar")
        print(f"  {'-'*35} {'-'*10} {'-'*8}  {'-'*20}")

        for col_name, info in sorted_cols:
            n = info["null_count"]
            pct = info["null_pct"]
            bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
            if n == 0:
                print(f"  {col_name:<35} {'-':>10} {'0.00%':>8}  {'░' * 20}")
            else:
                print(f"  {col_name:<35} {n:>10,} {pct:>7.2f}%  {bar}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan null rates across all market data tables.")
    parser.add_argument("--table", type=str, default=None, help="Scan a specific table only")
    parser.add_argument("--latest-only", action="store_true", help="Only scan the latest partition")
    parser.add_argument("--json", action="store_true", help="Output JSON format")
    parser.add_argument("--layer", type=str, choices=["daily", "quarterly"], default=None,
                        help="Filter by layer (daily or quarterly)")
    args = parser.parse_args()

    con = duckdb.connect(database=":memory:")

    try:
        if args.table:
            tables = [(args.layer or "daily", args.table)]
            if args.layer is None:
                if not (DAILY_DIR / args.table).exists():
                    if (QUARTERLY_DIR / args.table).exists():
                        tables = [("quarterly", args.table)]
                    else:
                        print(f"Table '{args.table}' not found in daily/ or quarterly/", file=sys.stderr)
                        return 1
        else:
            tables = _discover_tables()

        if args.layer:
            tables = [(l, t) for l, t in tables if l == args.layer]

        if not tables:
            print("No tables found.", file=sys.stderr)
            return 1

        results = []
        for layer, table_name in tables:
            r = scan_table(con, table_name, layer, latest_only=args.latest_only)
            results.append(r)

        print_report(results, json_output=args.json)

    finally:
        con.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
