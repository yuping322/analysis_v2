#!/usr/bin/env python3
"""修复 data_cache 中的数据质量问题。

修复范围:
  1. stock_daily: 删除中文列 (振幅/涨跌额/股票代码)、填充 date 列、修复 _source 值
  2. stock_valuation: 填充 date/pub_date 列、删除污染列 (change_pct/close/pe_ratio_static)
  3. backfill stock_daily.turnover_rate/total_shares 从 daily_basic/stock_valuation

用法:
  python scripts/fix_data_quality.py                    # 执行修复
  python scripts/fix_data_quality.py --dry-run           # 仅预览
  python scripts/fix_data_quality.py --table stock_daily # 仅修复指定表

安全:
  - 使用临时文件 + 原子重命名，中断不损坏数据
  - 修复前记录统计信息
"""

from __future__ import annotations

import argparse
import logging
import os
import re

import numpy as np
import pandas as pd

from analysis_v2.core.config import CACHE_DIR

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── 配置 ──────────────────────────────────────────────────────────────

MARKET_DATA_DIR = CACHE_DIR / "market_data" / "daily"

CHINESE_COLS = {"振幅", "涨跌额", "股票代码"}

POLLUTION_COLS = {"change_pct", "close", "pe_ratio_static"}

BAD_SOURCE_VALUES = {"nan", "None", "none", "NONE"}

# 分区目录正则: date=YYYY-MM-DD
PARTITION_RE = re.compile(r"date=(\d{4}-\d{2}-\d{2})")

# 需要修复的日频表（不包含 daily_basic）
DAILY_TABLES = ["stock_daily", "stock_valuation"]


# ── 辅助函数 ──────────────────────────────────────────────────────────


def _parse_partition_date(partition_dir: str) -> str | None:
    """从分区目录名提取日期字符串，如 'date=2026-07-17' → '2026-07-17'"""
    m = PARTITION_RE.match(partition_dir)
    return m.group(1) if m else None


def _get_partitions(table: str) -> list[tuple[str, str]]:
    """获取表的所有分区，返回 [(dir_name, date_str), ...] 列表"""
    table_dir = MARKET_DATA_DIR / table
    if not table_dir.is_dir():
        logger.warning("Table directory not found: %s", table_dir)
        return []

    partitions = []
    for d in sorted(table_dir.iterdir()):
        if not d.is_dir():
            continue
        date_str = _parse_partition_date(d.name)
        if date_str:
            partitions.append((d.name, date_str))
    return partitions


def _atomic_write(df: pd.DataFrame, target_path: str) -> None:
    """原子写入 Parquet：写入临时文件后重命名"""
    tmp = target_path + f".tmp_{os.getpid()}.parquet"
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, target_path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _read_partition(table: str, partition_dir: str) -> pd.DataFrame:
    """读取指定分区的 Parquet 文件"""
    p = MARKET_DATA_DIR / table / partition_dir
    parquet_files = sorted(p.glob("*.parquet"))
    if not parquet_files:
        return pd.DataFrame()
    return pd.read_parquet(str(parquet_files[0]))


def _get_parquet_path(table: str, partition_dir: str) -> str | None:
    """获取分区中的第一个 parquet 文件路径"""
    p = MARKET_DATA_DIR / table / partition_dir
    files = sorted(p.glob("*.parquet"))
    return str(files[0]) if files else None


def _print_null_report(df: pd.DataFrame, label: str) -> None:
    """打印 NULL 列报告"""
    null_cols = [(c, df[c].isna().sum()) for c in df.columns if df[c].isna().any()]
    if null_cols:
        for c, n in sorted(null_cols, key=lambda x: -x[1]):
            pct = n * 100 // len(df)
            if pct > 0:
                logger.info("    %s: %s nulls=%d/%d (%d%%)", label, c, n, len(df), pct)


def _print_source_report(df: pd.DataFrame, label: str) -> None:
    """打印 _source 值分布"""
    if "_source" not in df.columns:
        return
    counts = df["_source"].value_counts(dropna=False).to_dict()
    logger.info("    %s _source: %s", label, counts)


# ── 修复函数 ──────────────────────────────────────────────────────────


def fix_stock_daily_partition(df: pd.DataFrame, date_str: str) -> pd.DataFrame:
    """修复单个 stock_daily 分区。

    Args:
        df: 原始 DataFrame
        date_str: 分区日期字符串 (YYYY-MM-DD)

    Returns:
        修复后的 DataFrame
    """
    result = df.copy()

    # 1. 删除中文列
    for col in CHINESE_COLS:
        if col in result.columns:
            result = result.drop(columns=[col])
            logger.debug("  Dropped Chinese column: %s", col)

    # 2. 填充 date 列
    if "date" in result.columns:
        bad_date = result["date"].isna()
        if bad_date.any():
            result.loc[bad_date, "date"] = pd.Timestamp(date_str)
            logger.debug("  Filled date for %d rows", bad_date.sum())
    else:
        result["date"] = pd.Timestamp(date_str)

    # 3. 修复 _source 值：'nan'/'None' 字符串替换为 True NaN
    if "_source" in result.columns:
        bad_mask = result["_source"].astype(str).isin(BAD_SOURCE_VALUES)
        if bad_mask.any():
            result.loc[bad_mask, "_source"] = np.nan
            logger.debug(
                "  Fixed _source for %d rows (bad string -> NaN)", bad_mask.sum()
            )

    return result


def fix_stock_valuation_partition(df: pd.DataFrame, date_str: str) -> pd.DataFrame:
    """修复单个 stock_valuation 分区。"""
    result = df.copy()

    # 1. 填充 date 列
    if "date" in result.columns:
        bad_date = result["date"].isna()
        if bad_date.any():
            result.loc[bad_date, "date"] = pd.Timestamp(date_str)
            logger.debug("  Filled date for %d rows", bad_date.sum())
    else:
        result["date"] = pd.Timestamp(date_str)

    # 2. 填充 pub_date 列
    if "pub_date" in result.columns:
        bad_pub = result["pub_date"].isna()
        if bad_pub.any():
            result.loc[bad_pub, "pub_date"] = pd.Timestamp(date_str)
            logger.debug("  Filled pub_date for %d rows", bad_pub.sum())

    # 3. 删除污染列
    for col in POLLUTION_COLS:
        if col in result.columns:
            result = result.drop(columns=[col])
            logger.debug("  Dropped pollution column: %s", col)

    # 4. 修复 _source 值
    if "_source" in result.columns:
        bad_mask = result["_source"].astype(str).isin(BAD_SOURCE_VALUES)
        if bad_mask.any():
            result.loc[bad_mask, "_source"] = np.nan
            logger.debug("  Fixed _source for %d rows", bad_mask.sum())

    return result


def backfill_daily_from_basic(df: pd.DataFrame, date_str: str) -> pd.DataFrame:
    """从 daily_basic 回填 stock_daily 的 turnover_rate 和 total_shares"""
    result = df.copy()

    turn_col = "turnover_rate" if "turnover_rate" in result.columns else None
    share_col = "total_shares" if "total_shares" in result.columns else None

    if turn_col is None and share_col is None:
        return result

    if result.get("symbol") is None:
        return result

    # Read daily_basic for this date
    basic_partition = f"date={date_str}"
    basic_dir = MARKET_DATA_DIR / "daily_basic" / basic_partition
    if not basic_dir.is_dir():
        logger.debug("  daily_basic not found for %s, skipping backfill", date_str)
        return result

    basic_files = sorted(basic_dir.glob("*.parquet"))
    if not basic_files:
        return result

    try:
        basic_df = pd.read_parquet(str(basic_files[0]))
    except Exception:
        logger.warning("  Failed to read daily_basic for %s", date_str)
        return result

    if basic_df.empty or "symbol" not in basic_df.columns:
        return result

    # Ensure symbol compatibility
    result["symbol"] = result["symbol"].astype(str)
    basic_df["symbol"] = basic_df["symbol"].astype(str)

    # Build backfill map
    basic_map = basic_df.set_index("symbol")

    # Backfill turnover_rate
    if turn_col:
        turn_na = result[turn_col].isna()
        if turn_na.any() and "turnover_rate" in basic_map.columns:
            filled = result.loc[turn_na, "symbol"].map(basic_map["turnover_rate"])
            result.loc[turn_na, turn_col] = filled
            filled_count = filled.notna().sum()
            if filled_count > 0:
                logger.debug("  Backfilled turnover_rate for %d rows", filled_count)

    # Backfill total_shares from daily_basic.total_share
    if share_col:
        share_na = result[share_col].isna()
        if share_na.any() and "total_share" in basic_map.columns:
            filled = result.loc[share_na, "symbol"].map(basic_map["total_share"])
            result.loc[share_na, share_col] = filled
            filled_count = filled.notna().sum()
            if filled_count > 0:
                logger.debug("  Backfilled total_shares for %d rows", filled_count)

    return result


def backfill_valuation_from_basic(df: pd.DataFrame, date_str: str) -> pd.DataFrame:
    """从 daily_basic 回填 pcf_ratio/peg_ratio（daily_basic 没有这些字段，暂不处理）"""
    return df


# ── 主流程 ────────────────────────────────────────────────────────────


def fix_table(table: str, dry_run: bool = False) -> dict:
    """修复指定表的所有分区。"""
    partitions = _get_partitions(table)
    if not partitions:
        logger.info("No partitions found for %s", table)
        return {}

    logger.info("Fixing %s: %d partitions", table, len(partitions))
    stats = {}

    for partition_dir, date_str in partitions:
        parquet_path = _get_parquet_path(table, partition_dir)
        if not parquet_path:
            continue

        df = _read_partition(table, partition_dir)
        if df.empty:
            continue

        # 修复前统计
        logger.info(
            "  %s (date=%s): %d rows, %d cols",
            partition_dir,
            date_str,
            len(df),
            len(df.columns),
        )
        _print_null_report(df, "Before")

        # 应用修复
        if table == "stock_daily":
            fixed = fix_stock_daily_partition(df, date_str)
            fixed = backfill_daily_from_basic(fixed, date_str)
        elif table == "stock_valuation":
            fixed = fix_stock_valuation_partition(df, date_str)
            fixed = backfill_valuation_from_basic(fixed, date_str)
        else:
            logger.warning("Unknown table: %s, skipping", table)
            continue

        # 修复后统计
        _print_null_report(fixed, "After")
        _print_source_report(fixed, "After")

        if not dry_run and parquet_path:
            _atomic_write(fixed, parquet_path)
            logger.info("    => Written %d rows to %s", len(fixed), parquet_path)

        stats[date_str] = {
            "rows": len(fixed),
            "status": "fixed" if not dry_run else "preview",
        }

    return stats


def main():
    parser = argparse.ArgumentParser(description="Fix data_cache data quality issues")
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview only, don't write"
    )
    parser.add_argument(
        "--table",
        choices=[*DAILY_TABLES, "all"],
        default="all",
        help="Table to fix",
    )
    args = parser.parse_args()

    tables = DAILY_TABLES if args.table == "all" else [args.table]

    total_fixed = 0
    total_partitions = 0

    for table in tables:
        stats = fix_table(table, dry_run=args.dry_run)
        fixed = sum(1 for s in stats.values() if s.get("status") == "fixed")
        total_fixed += fixed
        total_partitions += len(stats)
        logger.info(
            "%s: %d/%d partitions %s",
            table,
            fixed,
            len(stats),
            "fixed" if not dry_run else "previewed",
        )

    if args.dry_run:
        logger.info("DRY RUN complete. Run without --dry-run to apply.")
    else:
        logger.info(
            "Done. Fixed %d/%d partitions across %d tables",
            total_fixed,
            total_partitions,
            len(tables),
        )


if __name__ == "__main__":
    main()
