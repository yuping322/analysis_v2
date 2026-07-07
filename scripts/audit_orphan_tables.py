"""审计无 Plan 的孤儿表 — 检查 Parquet 数据存在但 plans.py 未注册的表。

Exit codes:
  0 = no orphans
  1 = orphans found
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

from analysis_v2.data_download.plans import ALL_PLAN
from analysis_v2.core.schemas import get_table_schema, list_tables

CACHE_DIR = Path("data_cache/market_data")
LAYERS = ["daily", "meta", "snapshot", "quarterly", "event"]


def discover_all_data_tables() -> set[str]:
    """All tables that have actual parquet data on disk."""
    tables = set()
    for layer in LAYERS:
        path = CACHE_DIR / layer
        if not path.is_dir():
            continue
        for d in path.iterdir():
            if not d.is_dir() or d.name.startswith("_"):
                continue
            has_parquet = any(
                p.suffix == ".parquet" or (p.is_dir() and any(p.glob("*.parquet")))
                for p in d.iterdir()
            )
            if has_parquet:
                tables.add(d.name)
    return tables


def tables_in_plan() -> set[str]:
    """All table names referenced in plans.py across all stages."""
    names = set()
    for stage in ALL_PLAN.stages:
        names.update(stage.tables)
    return names


def table_statistics(table: str) -> dict:
    """Gather basic stats: date column, _source, normalizer use, partition count."""
    result = {
        "table": table,
        "in_schema": get_table_schema(table) is not None,
        "has_normalizer": True if get_table_schema(table) else False,
        "estimated_partitions": 0,
        "any_partition_data": False,
        "sample_date_dtype": None,
        "has_source_col": None,
    }

    schema_def = get_table_schema(table)
    if schema_def is None:
        result["has_normalizer"] = False
        # Try to peek at raw parquet anyway
        for layer in LAYERS:
            path = CACHE_DIR / layer / table
            if not path.exists():
                continue
            if path.is_dir():
                # Check partition dir or flat parquet
                subdirs = sorted(path.iterdir())
                if not subdirs:
                    continue
                first = subdirs[0]
                try:
                    if first.is_dir():
                        files = list(first.glob("*.parquet"))
                        if files:
                            pf = pq.read_schema(files[0])
                            cols = pf.names
                            result["sample_schema"] = cols[:20]
                            result["has_source_col"] = "_source" in cols
                            # detect date column
                            for c in cols:
                                if "date" in c.lower():
                                    result["detected_date_col"] = c
                                    break
                            result["any_partition_data"] = True
                            result["estimated_partitions"] = len(subdirs)
                            break
                    elif first.suffix == ".parquet":
                        pf = pq.read_schema(first)
                        cols = pf.names
                        result["sample_schema"] = cols[:20]
                        result["has_source_col"] = "_source" in cols
                        result["any_partition_data"] = True
                        result["estimated_partitions"] = 1
                        break
                except Exception:
                    pass
        return result

    layer = schema_def.storage_layer
    partition_by = schema_def.partition_by
    base = CACHE_DIR / layer / table

    if not base.exists():
        return result

    if partition_by is None or table in {"theme_meta", "theme_stock"}:
        files = list(base.glob("*.parquet"))
        result["estimated_partitions"] = len(files)
        result["any_partition_data"] = len(files) > 0
        if files:
            try:
                pf = pq.read_schema(files[0])
                result["has_source_col"] = "_source" in pf.names
            except Exception:
                pass
        return result

    # Partitioned by date
    parts = [d for d in base.iterdir() if d.is_dir() and d.name.startswith(f"{partition_by}=")]
    result["estimated_partitions"] = len(parts)
    for d in sorted(parts, reverse=True)[:3]:
        try:
            files = list(d.glob("*.parquet"))
            if not files:
                continue
            pf = pq.read_schema(files[0])
            result["has_source_col"] = "_source" in pf.names
            result["any_partition_data"] = True
            break
        except Exception:
            pass

    return result


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Audit tables with parquet data not in plans.py"
    )
    parser.add_argument("--json", action="store_true", help="Output JSON")
    parser.add_argument(
        "--dry-run", action="store_true", default=True,
        help="Only list; don't output recommendations as actions",
    )
    args = parser.parse_args()

    all_data = discover_all_data_tables()
    planned = tables_in_plan()
    orphans = sorted(all_data - planned)

    details = []
    for table in orphans:
        stats = table_statistics(table)
        detail = f"  {table}: "
        if stats["in_schema"]:
            detail += "schema=registered, "
        else:
            detail += "schema=UNREGISTERED, "
        detail += f"partitions={stats['estimated_partitions']}"
        if stats["has_source_col"] is True:
            detail += ", _source=YES"
        elif stats["has_source_col"] is False:
            detail += ", _source=NO"
        else:
            detail += ", _source=UNKNOWN"

        # Recommendation
        if not stats["in_schema"]:
            detail += " → RECOMMEND: delete stale data (no schema)"
        elif stats["has_source_col"] is False:
            detail += " → RECOMMEND: add normalizer or delete"
        else:
            detail += " → RECOMMEND: add to plans.py"

        details.append(detail)

    orphaned_in_schema = [t for t in orphans if get_table_schema(t) is not None]
    orphaned_no_schema = [t for t in orphans if get_table_schema(t) is None]

    if args.json:
        output = {
            "total_on_disk": len(all_data),
            "total_in_plans": len(planned),
            "orphan_count": len(orphans),
            "orphans_with_schema": orphaned_in_schema,
            "orphans_without_schema": orphaned_no_schema,
            "details": details,
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        print("=== Orphan Table Audit ===")
        print(f"Tables on disk: {len(all_data)}")
        print(f"Tables in plans.py: {len(planned)}")
        print(f"Orphans (not in plans): {len(orphans)}")
        print("")
        if orphans:
            print("Orphans with schema (can add to plans.py):")
            for t in orphaned_in_schema:
                print(f"  {t}")
            if orphaned_no_schema:
                print("\nOrphans WITHOUT schema (stale data — recommend delete):")
                for t in orphaned_no_schema:
                    print(f"  {t}")
            print("\nDetails:")
            for d in details:
                print(d)
        else:
            print("No orphan tables found.")

    return 0 if not orphans else 1


if __name__ == "__main__":
    sys.exit(main())
