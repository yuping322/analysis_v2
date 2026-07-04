"""统一数据补齐脚本 - 使用正确的 pipeline (DataFetcher.fetch() → StoreManager → normalize_for_storage)

检测和补充所有已知的历史数据缺口。
不走 to_parquet() 旁路，全部通过 DataFetcher.fetch() 写入。
"""
from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, timedelta, date
from pathlib import Path

import pandas as pd

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.schemas import get_table_schema, list_tables
from analysis_v2.data_download.fetcher import DataFetcher
from analysis_v2.data_download.data_writer import repair_partition_date_types, detect_schema_drift, fix_all_schema_drift, fix_partition_schema

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("backfill_runner")

# Expected earliest data dates for tables (to avoid counting pre-data gaps)
TABLE_EARLIEST: dict[str, str] = {
    "stock_daily": "2013-01-04",
    "stock_valuation": "2013-01-04",
    "adj_factor": "2013-01-04",
    "daily_basic": "2013-01-04",
    "index_daily_basic": "2013-01-04",
    "margin_trading": "2014-01-01",
    "stk_limit_price": "2013-01-04",
    "index_daily": "2013-01-04",
    "index_valuation": "2013-01-04",
    "industry_daily": "2013-01-04",
    "north_holdings": "2016-06-01",
    "north_money": "2016-06-01",
    "money_flow": "2020-01-01",
    "bond_yield": "2010-01-01",
    "shibor_rate": "2015-01-01",
}


def detect_gaps(table: str) -> dict:
    """检测指定表的历史数据缺口。频率感知：daily/monthly/quarterly 表使用对应粒度。"""
    from analysis_v2.data_download.data_writer import _get_manager

    schema = get_table_schema(table)
    if schema is None or schema.partition_by is None:
        return {"type": "non_partitioned", "info": "skip"}

    freq = getattr(schema, "frequency", "daily")
    storage_layer = getattr(schema, "storage_layer", "daily")
    partition_by = schema.partition_by or "date"

    manager = _get_manager()
    latest_part = manager.latest_partition_value(table)
    if latest_part is None:
        return {"type": "no_data", "info": "table has no data at all"}

    # 非 daily 表（event/none storage）不做每日粒度的 gap 检测
    if freq not in ("daily", "monthly", "weekly", "quarterly"):
        parts = manager.list_partitions(table)
        return {"type": "ok", "info": f"freq={freq}, partitions={len(parts)} latest={latest_part}"}

    try:
        from analysis_v2.data.router import AutoDataSource

        ds = AutoDataSource()
        calendar_df = ds.get_trading_calendar()
        if calendar_df is not None:
            trading_days = sorted(pd.to_datetime(calendar_df))

            # 按频率生成期望日期
            expected: set[str] = set()
            if freq == "monthly":
                # 每月末交易日
                months = set()
                for d in trading_days:
                    m = (d.year, d.month)
                    if m not in months:
                        months.add(m)
                        expected.add(d.strftime("%Y-%m-%d"))
            elif freq == "quarterly":
                # 季末（3/6/9/12月最后一个交易日）
                quarters = set()
                for d in trading_days:
                    if d.month in (3, 6, 9, 12):
                        q = (d.year, d.month)
                        if q not in quarters:
                            quarters.add(q)
                            expected.add(d.strftime("%Y-%m-%d"))
            elif freq == "weekly":
                # 每周最后一个交易日
                current_week = None
                for d in trading_days:
                    w = d.isocalendar()[:2]  # (year, week)
                    if w != current_week:
                        current_week = w
                        expected.add(d.strftime("%Y-%m-%d"))
            else:
                # daily: 全部交易日
                expected = {d.strftime("%Y-%m-%d") for d in trading_days}

            # 限制到合理历史范围
            earliest_allowed = TABLE_EARLIEST.get(table, "2005-01-01")
            expected = {d for d in expected if d >= earliest_allowed}

            existing_partitions = set(manager.list_partitions(table))
            missing = sorted(expected - existing_partitions)

            # 少于 5 天缺口不报（可能是非交易日误报）
            if len(missing) <= 5:
                missing = []

            return {
                "type": "gap_detected",
                "table": table,
                "frequency": freq,
                "total_possible_days": len(expected),
                "existing_partitions": len(existing_partitions),
                "missing_count": len(missing),
                "missing_dates": missing[:20],
                "earliest": min(existing_partitions) if existing_partitions else None,
                "latest": latest_part,
                "latest_part": latest_part,
            }
        else:
            parts = manager.list_partitions(table)
            return {
                "type": "ok",
                "info": f"no trading calendar, freq={freq}, partitions={len(parts)}",
            }
    except Exception as e:
        logger.warning("Failed to detect gaps for %s: %s", table, e)

    parts = manager.list_partitions(table)
    return {"type": "ok", "info": f"freq={freq}, partitions={len(parts)} latest={latest_part}"}


def scan_all_tables():
    """扫描所有表的实际数据缺口。"""
    all_tables = list_tables()
    results = {}
    gaps = {}

    logger.info("Scanning %d tables for gaps...", len(all_tables))
    for table in sorted(all_tables):
        result = detect_gaps(table)
        t = result["type"]
        if t == "no_data":
            logger.info("  %-30s: [NO DATA]", table)
            results[table] = result
        elif t == "gap_detected":
            n = result["missing_count"]
            logger.info(
                "  %-30s: %5d missing dates (earliest=%s, latest=%s, total=%d)",
                table, n, result["earliest"], result["latest"], result["existing_partitions"],
            )
            results[table] = result
            if n > 30:
                gaps[table] = result
        elif t == "ok":
            pass
        else:
            logger.info("  %-30s: [%s] %s", table, t, result.get("info", ""))

    return results, gaps


def backfill_table(
    table: str,
    symbols: list[str] | None = None,
    years: int = 5,
) -> dict:
    """使用正确 pipeline (DataFetcher.fetch()) 补齐一个表的历史数据。

    全部通过 DataFetcher → AutoDataSource → TushareAdapter → DataNormalizer → StoreManager → normalize_for_storage

    Returns:
        {success, table, elapsed}
    """
    from analysis_v2.core.symbols import get_commercial_symbols
    from analysis_v2.data_download.config import BACKFILL_YEARS

    if symbols is None:
        try:
            symbols = get_commercial_symbols()[:900]
        except Exception:
            from analysis_v2.data_download.config import DEFAULT_SYMBOLS
            symbols = DEFAULT_SYMBOLS

    fetcher = DataFetcher()

    start = time.time()
    logger.info("=== Backfill %s: %d symbols, %d years ===", table, len(symbols), years)

    try:
        success = fetcher.backfill(
            symbols=symbols,
            years=BACKFILL_YEARS,
            tables=[table],
            force=True,
        )
    except Exception as e:
        logger.error("Backfill %s failed: %s", table, e)
        success = False

    elapsed = time.time() - start
    logger.info("=== Backfill %s: %s (%.1fs) ===", table, "SUCCESS" if success else "FAILED", elapsed)

    return {"success": success, "table": table, "symbols": len(symbols), "elapsed": elapsed}


def fix_date_types(dry_run: bool = True):
    """修复所有表的 date 列类型不一致 (ns→us 或 large_string→date32)。

    通过 detect_schema_drift() 检测，fix_partition_schema() 修复。
    现在能检测所有类型的 date 列漂移（large_string, dictionary<string>, timestamp[us] 等 → date32[day]）。
    """
    from analysis_v2.core.schemas import list_tables_by_frequency

    daily_tables = list_tables_by_frequency("daily")
    results = {}
    for table in sorted(daily_tables):
        drift = detect_schema_drift(table)
        if drift:
            result = repair_partition_date_types(table, dry_run=dry_run)
            if result:
                results[table] = result
                logger.info("  %-30s: %d partitions with date drift", table, len(result))
    if not results:
        logger.info("  All partitions have consistent date types (date32[day])")
    return results


def fix_schemas(dry_run: bool = True):
    """修复所有表的 schema 漂移（date 类型 + 列顺序 + 缺失列）。

    通过 fix_all_schema_drift() 一次修复所有日频表的问题分区。
    比 fix_date_types 更全面：同时修复 date 类型、列顺序、缺失列等问题。
    """
    logger.info("=" * 60)
    logger.info("Phase: Fix all schema drift")
    logger.info("=" * 60)

    results = fix_all_schema_drift(dry_run=dry_run)
    
    total_drift = sum(results.values())
    total_tables = len(results)
    
    logger.info("")
    if dry_run:
        logger.info("DRY RUN SUMMARY: %d tables have %d drift partitions", total_tables, total_drift)
        logger.info("Run with --apply to fix them")
    else:
        logger.info("FIX SUMMARY: fixed %d drift partitions across %d tables", total_drift, total_tables)

    return results


def run():
    """主入口：检测 + 修复 + 报告"""
    logger.info("=" * 60)
    logger.info("Phase 1: Scan for data gaps")
    logger.info("=" * 60)

    _, gaps = scan_all_tables()

    logger.info("\n\n=== GAP SUMMARY ===")
    logger.info("Tables with significant gaps (>30 missing dates):")
    for table, info in sorted(gaps.items()):
        logger.info("  %-30s: %d missing (earliest=%s, latest=%s)",
                    table, info["missing_count"], info["earliest"], info["latest"])

    logger.info("\n\n" + "=" * 60)
    logger.info("Phase 2: Check date type consistency")
    logger.info("=" * 60)
    fix_date_types(dry_run=True)

    logger.info("\n\n" + "=" * 60)
    logger.info("Next steps:")
    logger.info("  uv run python3 scripts/backfill_runner.py --backfill <table>")
    logger.info("  uv run python3 scripts/backfill_runner.py --fix-dates")
    logger.info("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Unified data backfill runner")
    parser.add_argument("--scan-only", action="store_true", help="只扫描缺口")
    parser.add_argument("--backfill", type=str, help="补齐指定表的历史缺口")
    parser.add_argument("--years", type=int, default=8, help="回填年数（默认8年）")
    parser.add_argument("--fix-dates", action="store_true", help="修复 date 列类型 → date32[day]（旧方式）")
    parser.add_argument("--fix-schemas", action="store_true", help="全面修复 schema 漂移（date 类型 + 列顺序 + 缺失列）")
    parser.add_argument("--apply", action="store_true", help="实际执行修复（默认 dry-run）")
    parser.add_argument("--dry-run", action="store_true", help="预览模式（不实际写入）")
    args = parser.parse_args()

    if args.scan_only:
        scan_all_tables()
    elif args.backfill:
        backfill_table(args.backfill, years=args.years)
    elif args.fix_schemas:
        fix_schemas(dry_run=not args.apply)
    elif args.fix_dates:
        fix_date_types(dry_run=not args.apply)
    else:
        run()
