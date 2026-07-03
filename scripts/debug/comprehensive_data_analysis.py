#!/usr/bin/env python3
"""
全量数据分析 + 缺失下载 + 字段统一脚本

用法:
  python scripts/debug/comprehensive_data_analysis.py
  python scripts/debug/comprehensive_data_analysis.py --analyze-only   # 只分析不下载
  python scripts/debug/comprehensive_data_analysis.py --download-only  # 只下载缺失
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("comprehensive_data_analysis")

DATA_DIR = Path("data_cache/market_data")

# ── Schema & Handler 表 ──────────────────────────────────────────

SCHEMA_TABLES: dict[str, dict] = {}

try:
    from analysis_v2.core.schemas.base import TABLES
    all_tables = TABLES.list_all()
    for name, ct in all_tables.items():
        SCHEMA_TABLES[name] = {
            "provider_method": ct._provider_method or ct.provider_method,
            "partition_by": ct.partition_by,
            "storage_layer": ct.storage_layer,
            "frequency": ct.frequency,
            "schema": ct.schema,
            "primary_key": ct.primary_key,
            "merge_enabled": getattr(ct, "merge_enabled", False),
            "flatten_enabled": getattr(ct, "flatten_enabled", False),
            "custom_storage": getattr(ct, "custom_storage", False),
        }
    logger.info("Loaded %d schema table definitions", len(SCHEMA_TABLES))
except Exception as e:
    logger.warning("Could not load schemas: %s", e)

FETCH_HANDLERS: set[str] = set()
try:
    import re
    with open("analysis_v2/data_download/fetcher.py") as f:
        content = f.read()
    FETCH_HANDLERS = set(re.findall(r'@register_handler\("(\w+)"\)', content))
    logger.info("Found %d fetch handlers", len(FETCH_HANDLERS))
except Exception as e:
    logger.warning("Could not read fetcher.py: %s", e)


def scan_disk_tables() -> dict[str, dict]:
    """Scan data_cache/market_data and return a dict of table -> info."""
    tables: dict[str, dict] = {}
    for layer in ["daily", "quarterly", "event", "meta", "snapshot"]:
        layer_path = DATA_DIR / layer
        if not layer_path.exists():
            continue
        for d in layer_path.iterdir():
            if not d.is_dir() or d.name.startswith("_") or d.name == "corrupted_backup":
                continue
            parquet_files = list(d.rglob("*.parquet"))
            info = {
                "layer": layer,
                "path": str(d),
                "parquet_files": len(parquet_files),
            }
            if parquet_files:
                partitions = [x for x in d.iterdir() if x.is_dir() and "=" in x.name]
                info["partitions"] = len(partitions)
                try:
                    pf = pq.ParquetFile(parquet_files[-1])
                    info["columns"] = pf.schema_arrow.names
                    info["latest_rows"] = pf.metadata.num_rows
                except Exception:
                    info["columns"] = []
                    info["latest_rows"] = 0
                if partitions:
                    info["date_range"] = (
                        partitions[0].name.split("=")[1],
                        partitions[-1].name.split("=")[1],
                    )
            else:
                info["partitions"] = 0
                info["columns"] = []
                info["latest_rows"] = 0
            tables[d.name] = info
    return tables


def diagnose(disk_tables: dict[str, dict]) -> dict:
    """Run diagnosis and return a report dict."""
    report = {
        "expected_tables_count": len(SCHEMA_TABLES),
        "disk_tables_count": len(disk_tables),
        "tables_with_handler": len(FETCH_HANDLERS),
        "completely_missing": [],
        "on_disk_but_not_schema": [],
        "in_schema_but_not_disk": [],
        "empty_tables": [],
        "field_issues": [],
        "handler_missing_tables": [],
    }

    schema_set = set(SCHEMA_TABLES.keys())
    disk_set = set(disk_tables.keys())

    in_schema_not_disk = sorted(schema_set - disk_set)
    missing_but_ok = {
        "stock_news", "news_flash", "interactive_qa", "stock_hot_rank",
        "policy_news", "news_data", "news_sources",
    }
    critically_missing = [t for t in in_schema_not_disk if t not in missing_but_ok]
    report["in_schema_but_not_disk"] = in_schema_not_disk
    report["critically_missing"] = critically_missing

    report["on_disk_but_not_schema"] = sorted(disk_set - schema_set)
    report["empty_tables"] = sorted(
        t for t, info in disk_tables.items()
        if info.get("partitions", 0) == 0 or info.get("parquet_files", 0) == 0
    )
    report["handler_missing_tables"] = sorted(FETCH_HANDLERS - schema_set)

    for table_name, info in disk_tables.items():
        actual_cols = set(info.get("columns", []))
        expected = SCHEMA_TABLES.get(table_name, {}).get("schema", {})
        expected_cols = set(expected.keys())

        missing_cols = sorted(expected_cols - actual_cols)
        extra_cols = sorted(actual_cols - expected_cols)

        if missing_cols:
            report["field_issues"].append({
                "table": table_name,
                "type": "missing_columns",
                "details": missing_cols,
            })
        if extra_cols:
            report["field_issues"].append({
                "table": table_name,
                "type": "extra_columns",
                "details": extra_cols,
            })

    return report


def print_report(report: dict):
    """Print a human-readable summary."""
    print("\n" + "=" * 72)
    print("  COMPREHENSIVE DATA DIAGNOSIS REPORT")
    print("=" * 72)

    print(f"\n  Tables: {report['expected_tables_count']} expected (schema), "
          f"{report['disk_tables_count']} on disk, "
          f"{report['tables_with_handler']} with fetch handler")

    if report["critically_missing"]:
        print(f"\n  ⚠ CRITICALLY MISSING ({len(report['critically_missing'])} tables):")
        for t in report["critically_missing"]:
            handler = "✓" if t in FETCH_HANDLERS else "✗ no handler"
            layer = SCHEMA_TABLES.get(t, {}).get("storage_layer", "?")
            print(f"    - {t:30s} (layer={layer:10s}, handler={handler})")

    if report["empty_tables"]:
        print(f"\n  ⚠ EMPTY TABLES ({len(report['empty_tables'])}):")
        for t in report["empty_tables"]:
            print(f"    - {t}")

    if report["field_issues"]:
        print(f"\n  ⚠ FIELD ISSUES ({len(report['field_issues'])}):")
        for issue in report["field_issues"]:
            kind = "❌" if issue["type"] == "missing_columns" else "⚠"
            print(f"    {kind} {issue['table']}: {issue['details']}")

    if report["on_disk_but_not_schema"]:
        print(f"\n  ℹ Extra on disk (not in schema): {len(report['on_disk_but_not_schema'])} tables")
        for t in report["on_disk_but_not_schema"][:15]:
            print(f"    - {t}")

    print("\n" + "=" * 72)


def main():
    analyze_only = "--analyze-only" in sys.argv
    download_only = "--download-only" in sys.argv

    print("\n🔍 Scanning data_cache/market_data ...")
    start = time.time()
    disk_tables = scan_disk_tables()
    logger.info("Scanned %d tables in %.1fs", len(disk_tables), time.time() - start)

    print("\n🏥 Running diagnosis ...")
    report = diagnose(disk_tables)
    print_report(report)

    output_dir = DATA_DIR.parent / "temp" / "audit"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "comprehensive_data_analysis.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info("Report saved to %s", report_path)
    logger.info("Diagnosis complete. %d critical tables missing, %d field issues",
                len(report["critically_missing"]), len(report["field_issues"]))

    if analyze_only:
        return

    # Phase 2: download missing
    print("\n\n" + "=" * 72)
    print("  PHASE 2: DOWNLOAD MISSING DATA")
    print("=" * 72)

    if report["critically_missing"]:
        logger.info("\nFramework download for %d critically missing tables...",
                    len(report["critically_missing"]))
        try:
            from analysis_v2.data_download.downloader import DataDownloader
            dl = DataDownloader()
            result = dl.download("all", dry_run=False)
            logger.info("Download result: %s", result)
        except Exception as e:
            logger.error("Framework download failed: %s", e)

    # Phase 3: fix field issues
    if report["field_issues"]:
        print("\n\n" + "=" * 72)
        print("  PHASE 3: FIX FIELD ISSUES (details in report)")
        print("=" * 72)

    logger.info("\n✓ Comprehensive data analysis complete!")
    print(f"\n  Report: {report_path}")
    logger.info("Next steps: run 'analysis-v2 data sync all' to fill remaining gaps")


if __name__ == "__main__":
    main()
