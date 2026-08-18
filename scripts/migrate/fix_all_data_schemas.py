#!/usr/bin/env python3
"""
统一数据 schema 修复脚本 — 扫描 data_cache/ 下所有 parquet，
按 CacheTable 定义重归一化，消灭列名/类型不一致。

旧的 78+ 个 fix_*.py 脚本都被这个文件替代。

用法:
    uv run python3 scripts/migrate/fix_all_data_schemas.py          # 修并写回
    uv run python3 scripts/migrate/fix_all_data_schemas.py --dry-run  # 只预览不写
    uv run python3 scripts/migrate/fix_all_data_schemas.py --verbose  # 详细日志
    uv run python3 scripts/migrate/fix_all_data_schemas.py --path data_cache/market_data/daily/stock_daily  # 只修指定路径
"""

from __future__ import annotations

import gc
import glob
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

# ── 项目路径 ──────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from analysis_v2.schemas.daily import (
    ADJ_FACTOR,
    AH_PREMIUM,
    BLOCK_TRADE,
    BOND_YIELD,
    CALL_AUCTION,
    DAILY_BASIC,
    DRAGON_TIGER,
    DRAGON_TIGER_DETAIL,
    INDEX_DAILY,
    INDEX_VALUATION,
    INDUSTRY_DAILY,
    LIMIT_DATA,
    MACRO_INDICATOR,
    MARGIN_TRADING,
    MARKET_SPOT,
    MONEY_FLOW,
    NORTH_HOLDINGS,
    NORTH_MONEY,
    STOCK_DAILY,
    STOCK_MINUTE,
    STOCK_VALUATION,
)
from analysis_v2.schemas.quarterly import (
    ANALYST_FORECAST,
    BALANCE_DETAILED,
    CASHFLOW_DETAILED,
    FINA_INDICATOR,
    FINANCE_INDICATORS,
    FINANCIAL_BALANCE,
    FINANCIAL_CASHFLOW,
    FINANCIAL_INCOME,
    GOODWILL,
    INCOME_DETAILED,
    INSTITUTION_HOLDINGS,
    SHAREHOLDER,
    TOP10_FLOAT_SHAREHOLDERS,
    TOP_SHAREHOLDERS,
)

from analysis_v2.core.store.normalize import normalize_for_storage
from analysis_v2.schemas.factor_schemas import FACTOR_BASE_SCHEMA

logger = logging.getLogger("fix_all_data_schemas")

# ── 注册表：table_name → (schema, primary_key) ─────────────────
TABLE_MAP: dict[str, dict[str, Any]] = {
    t.name: {"schema": t.schema, "primary_key": t.primary_key}
    for t in [
        STOCK_DAILY,
        STOCK_VALUATION,
        INDEX_DAILY,
        MONEY_FLOW,
        NORTH_MONEY,
        NORTH_HOLDINGS,
        BOND_YIELD,
        MACRO_INDICATOR,
        MARGIN_TRADING,
        LIMIT_DATA,
        BLOCK_TRADE,
        DRAGON_TIGER,
        DRAGON_TIGER_DETAIL,
        AH_PREMIUM,
        INDUSTRY_DAILY,
        INDEX_VALUATION,
        MARKET_SPOT,
        STOCK_MINUTE,
        CALL_AUCTION,
        ADJ_FACTOR,
        DAILY_BASIC,
        FINANCE_INDICATORS,
        FINANCIAL_INCOME,
        FINANCIAL_BALANCE,
        FINANCIAL_CASHFLOW,
        SHAREHOLDER,
        ANALYST_FORECAST,
        GOODWILL,
        TOP_SHAREHOLDERS,
        INSTITUTION_HOLDINGS,
        TOP10_FLOAT_SHAREHOLDERS,
        FINA_INDICATOR,
        INCOME_DETAILED,
        BALANCE_DETAILED,
        CASHFLOW_DETAILED,
    ]
}

# ── 没有注册 CacheTable 的额外目录（手动补齐） ─────────────────
EXTRA_DIR_MAP: dict[str, dict[str, Any]] = {
    "limit_up_pool": {"schema": None, "primary_key": ["symbol", "date"]},
    "limit_up_pool_enriched": {"schema": None, "primary_key": ["symbol", "date"]},
}


def get_schema_for_path(parquet_path: str) -> dict[str, Any] | None:
    """根据 parquet 路径推测应该使用的 schema。"""
    pp = parquet_path.replace("\\", "/")

    # 因子数据
    if "/factors/" in pp:
        return {"schema": FACTOR_BASE_SCHEMA, "primary_key": ["symbol", "date"]}

    # 市场数据：提取 table_name 从路径中
    # 路径格式: .../market_data/<storage_layer>/<table_name>/...
    parts = pp.split("/")
    for i, part in enumerate(parts):
        if part == "market_data" and i + 2 < len(parts):
            table_name = parts[i + 2]  # e.g., "stock_daily"
            if table_name in TABLE_MAP:
                return TABLE_MAP[table_name]
            if table_name in EXTRA_DIR_MAP:
                return EXTRA_DIR_MAP[table_name]
            # 尝试去掉 _daily/_monthly 后缀匹配
            for key in TABLE_MAP:
                if table_name.startswith(key) or key.startswith(table_name):
                    return TABLE_MAP[key]
            break

    # ML 数据路径
    if "/ml_data/" in pp or "/ml_models/" in pp:
        return None  # 不修 ML 数据（无 schema 定义）

    return None


def fix_parquet_file(
    parquet_path: str,
    schema_info: dict[str, Any],
    dry_run: bool = False,
) -> int:
    """修复单个 parquet 文件的 schema。返回修复的行数。"""
    try:
        df = pd.read_parquet(parquet_path)
    except Exception as e:
        logger.warning("   [SKIP] Cannot read %s: %s", parquet_path, e)
        return 0

    if df.empty:
        return 0

    # Extract Hive partition values from the path (e.g., date=2023-01-01/)
    pp_norm = parquet_path.replace("\\", "/")
    for segment in pp_norm.split("/"):
        if "=" in segment:
            k, v = segment.split("=", 1)
            if k in ("date", "year", "month", "day") and k not in df.columns:
                df[k] = v

    try:
        schema = schema_info.get("schema")
        primary_key = schema_info.get("primary_key")
        dfn = normalize_for_storage(
            df,
            schema=schema,
            primary_key=primary_key,
            preserve_extra=True,
        )
    except Exception as e:
        logger.warning("   [SKIP] normalize failed for %s: %s", parquet_path, e)
        return 0

    # 检查是否有变化
    has_changes = (
        list(df.columns) != list(dfn.columns)
        or df.dtypes.to_dict() != dfn.dtypes.to_dict()
        or len(df) != len(dfn)
    )

    if not has_changes and df.equals(dfn):
        return 0  # 无变化，跳过

    if dry_run:
        old_cols = set(df.columns)
        new_cols = set(dfn.columns)
        added = new_cols - old_cols
        removed = old_cols - new_cols
        changes = []
        if added:
            changes.append(f"+cols:{added}")
        if removed:
            changes.append(f"-cols:{removed}")
        logger.info("   [DRY-RUN] Would fix %s (%s)", parquet_path, "; ".join(changes))
        return len(dfn)

    # 原子写
    tmp_path = parquet_path + ".tmp_fix." + os.urandom(4).hex()
    try:
        dfn.to_parquet(tmp_path, index=False, compression="snappy")
        os.replace(tmp_path, parquet_path)
        logger.info("   [FIXED] %s (%d rows)", parquet_path, len(dfn))
        return len(dfn)
    except Exception as e:
        logger.error("   [FAIL] Write failed for %s: %s", parquet_path, e)
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        return 0


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="统一修复 data_cache/ 下所有 parquet 文件的 schema"
    )
    parser.add_argument("--dry-run", action="store_true", help="只预览不改写")
    parser.add_argument("--verbose", action="store_true", help="详细日志")
    parser.add_argument(
        "--path",
        type=str,
        default=None,
        help="指定路径（可选），例如 data_cache/market_data/daily/stock_daily",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="最多处理文件数（0=不限）",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    cache_dir = PROJECT_DIR / "data_cache"
    if not cache_dir.exists():
        logger.error("data_cache/ not found at %s", cache_dir)
        sys.exit(1)

    # 收集 parquet 文件
    if args.path:
        search_path = PROJECT_DIR / args.path
        if not search_path.exists():
            logger.error("Path not found: %s", search_path)
            sys.exit(1)
        parquet_files = sorted(
            glob.glob(str(search_path / "**" / "*.parquet"), recursive=True)
        )
    else:
        # 扫描 market_data 和 factors
        parquet_files = sorted(
            glob.glob(
                str(cache_dir / "market_data" / "**" / "*.parquet"), recursive=True
            )
        )
        parquet_files += sorted(
            glob.glob(str(cache_dir / "factors" / "**" / "*.parquet"), recursive=True)
        )

    if not parquet_files:
        logger.info("No parquet files found under %s", cache_dir)
        return

    logger.info("Found %d parquet files", len(parquet_files))

    if args.max_files > 0:
        parquet_files = parquet_files[: args.max_files]

    # 处理
    total_fixed = 0
    total_rows = 0
    total_skipped = 0
    start = time.time()

    for i, pf in enumerate(parquet_files):
        if (i + 1) % 100 == 0:
            elapsed = time.time() - start
            gc.collect()
            logger.info(
                "Progress: %d/%d files, %d fixed, %.1f files/sec",
                i + 1,
                len(parquet_files),
                total_fixed,
                (i + 1) / elapsed if elapsed > 0 else 0,
            )

        schema_info = get_schema_for_path(pf)
        if schema_info is None:
            total_skipped += 1
            continue

        rows = fix_parquet_file(pf, schema_info, dry_run=args.dry_run)
        if rows > 0:
            total_fixed += 1
            total_rows += rows

    elapsed = time.time() - start
    mode = "DRY-RUN" if args.dry_run else "LIVE"
    logger.info(
        "=== %s Complete: %d files fixed, %d rows, %d skipped, %.1f sec ===",
        mode,
        total_fixed,
        total_rows,
        total_skipped,
        elapsed,
    )


if __name__ == "__main__":
    main()
