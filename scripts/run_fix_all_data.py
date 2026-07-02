#!/usr/bin/env python3
"""统一数据修复脚本

修复所有数据集的 schema 不一致问题和坏数据。
在 data_cache/market_data/daily/{dataset}/ 上就地修复。

用法:
    python scripts/run_fix_all_data.py
    python scripts/run_fix_all_data.py --backfill   # 同时下载缺失的 stock_daily 数据
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis_v2.core.schemas import list_tables, get_table_schema
from analysis_v2.core.config import MARKET_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fix_data")

DATA_DIR = MARKET_DATA_DIR / "daily"


def get_target_schema(table_name: str) -> dict[str, str] | None:
    schema_def = get_table_schema(table_name)
    if schema_def is None:
        return None
    return schema_def.schema


def get_partition_date(part_dir: Path) -> str:
    return part_dir.name.split("=", 1)[1]


def needs_fix(actual_types: dict[str, str], target_types: dict[str, str]) -> list[str]:
    """Check if partition schema needs fixing. Returns column names to fix."""
    issues = []
    for col, target_type in target_types.items():
        actual = actual_types.get(col)
        if actual is None:
            issues.append(col)
            continue
        if col == "_source" and actual == "null":
            issues.append(col)
            continue
        if target_type == "date" and actual == "timestamp[ns]":
            issues.append(col)
            continue
        if target_type == "date" and actual.startswith("dictionary"):
            issues.append(col)
            continue
        if target_type == "float64" and actual == "int64":
            issues.append(col)
            continue
        if target_type == "string" and actual == "double":
            issues.append(col)
            continue
        if target_type == "int64" and actual == "float64":
            issues.append(col)
            continue
    return issues


def fix_partition_df(
    df: pd.DataFrame, target_types: dict[str, str]
) -> pd.DataFrame:
    for col, target_type in target_types.items():
        if col not in df.columns:
            df[col] = None
            continue
        if "_source" in target_types and col == "_source" and df[col].isna().all():
            df[col] = ""
            continue
        if target_type == "date" and str(df[col].dtype) in ("object", "datetime64[ns]"):
            df[col] = pd.to_datetime(df[col], errors="coerce").dt.date
        elif target_type == "float64" and str(df[col].dtype) == "int64":
            df[col] = df[col].astype(float)
        elif target_type == "string" and str(df[col].dtype) == "double":
            if col in ("symbol", "index_code", "industry_code", "buyer_broker", "seller_broker"):
                df[col] = df[col].apply(
                    lambda x: str(int(float(x))) if pd.notna(x) else ""
                )
                df[col] = df[col].astype(str)
        elif target_type == "int64" and str(df[col].dtype) == "float64":
            df[col] = df[col].astype("int64")
    return df


def fix_dataset(table_name: str) -> dict:
    target_types = get_target_schema(table_name)
    if target_types is None:
        return {"table": table_name, "status": "NO_SCHEMA", "fixed": 0, "total": 0}

    dataset_dir = DATA_DIR / table_name
    if not dataset_dir.exists():
        return {"table": table_name, "status": "NOT_FOUND", "fixed": 0, "total": 0}

    partitions = sorted(dataset_dir.glob("date=*/"))
    flat_files = list(dataset_dir.glob("*.parquet"))
    total = len(partitions)
    fixed = 0
    errors = 0

    # Flat parquet files
    for f in flat_files:
        try:
            df = pd.read_parquet(f)
            if "__index_level_0__" in df.columns:
                df = df.drop(columns=["__index_level_0__"])
            df = fix_partition_df(df, target_types)
            df.to_parquet(f, index=False)
        except Exception as e:
            logger.warning("  %s: flat error: %s", f.name, e)
            errors += 1

    for p in partitions:
        pfs = list(p.glob("*.parquet"))
        if not pfs:
            continue
        try:
            s = pq.read_schema(pfs[0])
            actual = {s[i].name: str(s[i].type) for i in range(len(s))}
        except Exception:
            errors += 1
            continue

        issues = needs_fix(actual, target_types)
        if not issues:
            continue

        try:
            df = pd.read_parquet(pfs[0])
            df = fix_partition_df(df, target_types)
            df.to_parquet(pfs[0], index=False)
            fixed += 1
        except Exception as e:
            logger.warning("  %s: fix error: %s", p.name, e)
            errors += 1

    return {
        "table": table_name,
        "status": "OK" if errors == 0 else "PARTIAL",
        "total": total,
        "fixed": fixed,
        "errors": errors,
    }


def backfill_stock_daily():
    """Backfill broken stock_daily partitions using tushare."""
    from analysis_v2.data.tushare_adapter import TushareDataSource

    logger.info("Starting stock_daily backfill from tushare...")
    ds = TushareDataSource()
    if not ds.is_available():
        logger.error("TushareDataSource not available")
        return

    dataset_dir = DATA_DIR / "stock_daily"
    partitions = sorted(dataset_dir.glob("date=*/"))

    target_types = get_target_schema("stock_daily")

    # Find bad partitions
    bad_dates = []
    for p in partitions:
        pfs = list(p.glob("*.parquet"))
        if not pfs:
            bad_dates.append(get_partition_date(p))
            continue
        try:
            s = pq.read_schema(pfs[0])
            actual = {s[i].name: str(s[i].type) for i in range(len(s))}
            rows = pq.ParquetFile(pfs[0]).metadata.num_rows
            if actual.get("_source") == "null" or rows < 500:
                bad_dates.append(get_partition_date(p))
        except Exception:
            bad_dates.append(get_partition_date(p))

    logger.info("Found %d bad partitions to backfill", len(bad_dates))
    if not bad_dates:
        logger.info("Nothing to backfill!")
        return

    for i, dt_str in enumerate(bad_dates):
        logger.info("  [%d/%d] Backfilling %s...", i + 1, len(bad_dates), dt_str)
        part_dir = dataset_dir / f"date={dt_str}"

        # Delete old partition
        if part_dir.exists():
            for f in part_dir.glob("*.parquet"):
                f.unlink()
            part_dir.rmdir()

        # Download from tushare
        try:
            df = ds.get_stock_daily(
                symbol="all", start_date=dt_str, end_date=dt_str, adjust="none"
            )
            if df is not None and not df.empty:
                df = fix_partition_df(df, target_types)
                import pyarrow as pa

                pq.write_to_dataset(
                    pa.Table.from_pandas(df),
                    root_path=str(dataset_dir),
                    partitioning_cols=["date"],
                    existing_data_behavior="overwrite_or_ignore",
                )
                logger.info("    Downloaded %d rows", len(df))
            else:
                logger.warning("    No data returned from tushare")
        except Exception as e:
            logger.error("    Backfill error for %s: %s", dt_str, e)

        if i < len(bad_dates) - 1:
            time.sleep(0.5)

    logger.info("Backfill complete")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Fix data schema issues")
    parser.add_argument("--dataset", help="Fix only this dataset")
    parser.add_argument("--backfill", action="store_true", help="Backfill missing stock_daily from tushare")
    args = parser.parse_args()

    all_tables = list_tables()
    tables_to_fix = all_tables.copy()

    # Also fix datasets not in schemas
    for d in sorted(DATA_DIR.iterdir()):
        if d.is_dir() and not d.name.startswith("_") and d.name not in tables_to_fix:
            tables_to_fix.append(d.name)

    if args.dataset:
        tables_to_fix = [t for t in tables_to_fix if t == args.dataset]

    logger.info("Starting data fix for %d datasets...", len(tables_to_fix))
    results = []
    for tname in tables_to_fix:
        logger.info("  Fixing: %s", tname)
        r = fix_dataset(tname)
        if r["fixed"] > 0 or r["errors"] > 0:
            logger.info("    fixed=%d, errors=%d, total=%d", r["fixed"], r["errors"], r["total"])
        results.append(r)

    total_fixed = sum(r["fixed"] for r in results)
    total_errors = sum(r["errors"] for r in results)
    logger.info("")
    logger.info("=" * 60)
    logger.info("Fix Summary: %d datasets processed", len(results))
    logger.info("  Total partitions fixed: %d", total_fixed)
    logger.info("  Total errors: %d", total_errors)
    logger.info("=" * 60)

    if args.backfill:
        backfill_stock_daily()


if __name__ == "__main__":
    main()
