"""Orphan Table Audit — market_data/ directories vs. plans.py entries

Usage:
    uv run python3 scripts/audit_orphan_tables.py [--json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# ── project root ──────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent.parent
MARKET = HERE / "data_cache" / "market_data"
SRC = HERE / "analysis_v2"


def get_planned_tables() -> set[str]:
    """Extract all table names from DAILY_PLAN and BULK_PLAN stages."""
    sys.path.insert(0, str(SRC))
    from analysis_v2.data_download.plans import BULK_PLAN, DAILY_PLAN

    planned: set[str] = set()
    for plan in [DAILY_PLAN, BULK_PLAN]:
        for stage in plan.stages:
            planned.update(stage.tables)
    return planned


def get_registered_schema_tables() -> set[str]:
    """All tables registered in CacheTable schemas (daily/monthly/quarterly/...)."""
    sys.path.insert(0, str(SRC))
    from analysis_v2.core.schemas import list_tables

    return set(list_tables())


def get_handler_tables() -> set[str]:
    """All tables that have a @register_handler in fetcher.py."""
    import ast
    import re

    fetcher_py = SRC / "data_download" / "fetcher.py"
    text = fetcher_py.read_text()
    handlers: set[str] = set()
    for m in re.finditer(r'@register_handler\("([^"]+)"\)', text):
        handlers.add(m.group(1))
    return handlers


def get_provider_methods() -> set[str]:
    """All `get_*` methods defined in efinance_adapter (primary adapter)."""
    import re

    ef_py = SRC / "data" / "efinance_adapter.py"
    text = ef_py.read_text()
    methods: set[str] = set()
    for m in re.finditer(r"def (get_\w+)\(", text):
        methods.add(m.group(1))
    return methods


def scan_directories() -> list[tuple[str, str, Path]]:
    """Scan market_data for all table directories, return (subdir, table_name, path)."""
    results: list[tuple[str, str, Path]] = []
    for subdir in ["daily", "quarterly", "snapshot", "event", "meta"]:
        d = MARKET / subdir
        if not d.exists():
            continue
        for entry in sorted(d.iterdir()):
            if not entry.is_dir():
                continue
            results.append((subdir, entry.name, entry))
    return results


def sample_parquet(path: Path) -> dict[str, Any]:
    """Read first parquet file in a directory and return column info."""
    files = list(path.rglob("*.parquet"))
    if not files:
        return {"sample_file": None, "columns": [], "row_count": 0, "has_source": None}
    try:
        import pandas as pd

        df = pd.read_parquet(files[0])
        return {
            "sample_file": str(files[0].relative_to(HERE)),
            "columns": list(df.columns),
            "row_count": len(df),
            "partitions": len(list(path.iterdir())),
            "dtypes": {c: str(df[c].dtype) for c in df.columns},
            "has_source": "_source" in df.columns,
            "date_cols": [
                c
                for c in df.columns
                if df[c].dtype in ("datetime64[ns]", "object")
                and "date" in c.lower()
            ],
        }
    except Exception as e:
        return {"sample_file": str(files[0].relative_to(HERE)), "error": str(e)}


def classify(
    table: str,
    planned: set[str],
    registered: set[str],
    handlers: set[str],
) -> str:
    """Classify an orphan table."""
    if table not in registered:
        return "needs_investigation"  # not even in schema
    if table in handlers:
        if table in planned:
            return "fully_handled"  # handler + planned, but wasn't picked up somehow
        return "missing_from_plan"  # handler exists, just not in plans.py
    if table not in handlers and table in registered:
        return "no_handler"  # schema exists but no fetch path
    return "unknown_path"


def recommend(
    table: str,
    classification: str,
    planned: set[str],
    registered: set[str],
) -> str:
    if classification == "fully_handled":
        return "no_action"
    if classification == "missing_from_plan":
        return "add_to_plan"
    if classification == "no_handler":
        # schema exists but no fetcher handler — likely computed/computed elsewhere
        if table in ("index_components", "index_spot", "index_weight"):
            return "verify_data_source"  # these are written by compute_index_valuation
        if table in (
            "stock_weekly",
            "stock_monthly",
            "index_weekly",
            "index_monthly",
        ):
            return "verify_backfill"  # written by _default_staged_plan backfill path
        if table in (
            "stock_minute",
            "index_minute",
        ):
            return "verify_standalone"  # standalone download, no handler, schema exists
        if table in ("adj_factor",):
            return "verify_backfill"  # adj_factor used in backfill plan
        if table in (
            "stock_suspend",
            "stk_limit_price",
            "daily_basic",
            "index_daily_basic",
        ):
            return "add_handler_and_plan"
        if table in (
            "stock_news",
            "news_flash",
            "news_sentiment_daily",
        ):
            return "handled_via_news_pipeline"  # news pipeline writes these
        if table in ("industry_news_sentiment", "concept_sentiment"):
            return "handled_via_sentiment_pipeline"
        if table in (
            "analyst_report",
            "insider_trade",
            "major_contract",
            "stock_announcement",
            "eco_calendar",
        ):
            return "handled_via_fetcher_but_register"
        return "investigate_write_source"
    if classification == "needs_investigation":
        return "check_stale_data"
    return "unknown"


def main() -> None:
    planned = get_planned_tables()
    registered = get_registered_schema_tables()
    handlers = get_handler_tables()

    entries = scan_directories()

    report: list[dict[str, Any]] = []
    for subdir, table, path in entries:
        if table in planned:
            continue  # not an orphan
        classification = classify(table, planned, registered, handlers)
        sample = sample_parquet(path)

        report.append(
            {
                "subdir": subdir,
                "table": table,
                "classification": classification,
                "recommendation": recommend(
                    table, classification, planned, registered
                ),
                "registered_in_schema": table in registered,
                "has_handler": table in handlers,
                "parquet": sample,
            }
        )

    # summary
    summary = {
        "total_orphans": len(report),
        "by_classification": {},
        "by_recommendation": {},
    }
    for r in report:
        c = r["classification"]
        summary["by_classification"][c] = summary["by_classification"].get(c, 0) + 1
        rec = r["recommendation"]
        summary["by_recommendation"][rec] = summary["by_recommendation"].get(rec, 0) + 1

    output = {"summary": summary, "tables": report}

    if "--json" in sys.argv:
        print(json.dumps(output, indent=2, ensure_ascii=False, default=str))
    else:
        print(f"Orphan tables: {summary['total_orphans']}")
        print()
        for r in report:
            tag = r["classification"]
            rec = r["recommendation"]
            cols = r["parquet"]["columns"]
            print(f"  {r['subdir']:10s} {r['table']:30s} [{tag:25s}] → {rec}")
            if cols:
                preview = ", ".join(cols[:6])
                print(f"  {'':10s} {'':30s}   cols: {preview}{'...' if len(cols) > 6 else ''}")
        print()
        for c, n in sorted(summary["by_classification"].items()):
            print(f"  {c:25s}: {n}")
        print()
        for r, n in sorted(summary["by_recommendation"].items()):
            print(f"  → {r:35s}: {n}")


if __name__ == "__main__":
    main()
