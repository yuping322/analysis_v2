#!/usr/bin/env python3
"""合并 dual-write 多文件分区为单个 data.parquet 文件。

背景：旧版 AtomicWriter bug 导致同一 Hive 分区目录下存在多个
.parquet 文件（例如 part_2026-01-04.parquet 和
part_2026-01-04.parquet.old.17438）。pyarrow 读取时 union 所有文件，
数据正确但 I/O 翻倍。

用法：
    uv run python scripts/migrate/consolidate_partitions.py --dry-run
    uv run python scripts/migrate/consolidate_partitions.py --table stock_valuation
    uv run python scripts/migrate/consolidate_partitions.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_BASE = Path("data_cache/market_data")

# 受影响表：碎片分区数 > 5（问题四扫描结果）
AFFECTED_TABLES: dict[str, dict] = {
    "stock_valuation": {"layer": "daily", "pk": ["symbol", "date"]},
    "stock_daily": {"layer": "daily", "pk": ["symbol", "date"]},
}


def consolidate_table(
    base: Path,
    table: str,
    meta: dict,
    dry_run: bool = False,
) -> dict:
    """合并单表所有多文件分区。"""
    table_dir = base / meta["layer"] / table
    if not table_dir.exists():
        logger.warning("目录不存在: %s", table_dir)
        return {"merged": 0, "skipped": 0, "errors": 0}

    stats = {"merged": 0, "skipped": 0, "errors": 0}

    for part_dir in sorted(table_dir.iterdir()):
        if not part_dir.is_dir():
            continue

        parquet_files = sorted(part_dir.glob("*.parquet"))
        if len(parquet_files) <= 1:
            stats["skipped"] += 1
            continue

        logger.info(
            "[%s] %s: %d files → merge",
            "DRY" if dry_run else "LIVE",
            part_dir.name,
            len(parquet_files),
        )

        if dry_run:
            stats["merged"] += 1
            continue

        try:
            # 1. 读所有文件并合并
            dfs = [pq.ParquetFile(str(f)).read().to_pandas() for f in parquet_files]
            merged = pd.concat(dfs, ignore_index=True)
            if meta["pk"]:
                merged = merged.drop_duplicates(subset=meta["pk"], keep="last")

            # 2. 备份旧文件（rename 而非先删后写，防止中断丢数据）
            bak_suffix = ".bak.merge"
            for f in parquet_files:
                bak = f.with_suffix(f.suffix + bak_suffix)
                f.rename(bak)

            # 3. 写入合并文件
            tmp = part_dir / "data.parquet.tmp"
            merged.to_parquet(tmp, index=False)
            tmp.rename(part_dir / "data.parquet")

            # 4. 确认写入成功后才删除备份
            if (part_dir / "data.parquet").exists():
                for f in parquet_files:
                    bak = f.with_suffix(f.suffix + bak_suffix)
                    if bak.exists():
                        bak.unlink()

            stats["merged"] += 1
        except Exception:
            logger.exception("合并失败: %s", part_dir)
            stats["errors"] += 1

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="合并 dual-write 多文件分区")
    parser.add_argument(
        "--table",
        help="仅合并指定表（默认：所有受影响表）",
    )
    parser.add_argument(
        "--base",
        default=str(DEFAULT_BASE),
        help=f"market_data 根目录（默认: {DEFAULT_BASE}）",
    )
    parser.add_argument("--dry-run", action="store_true", help="预览不执行")
    args = parser.parse_args()

    base = Path(args.base)
    if args.table:
        tables = {args.table: AFFECTED_TABLES.get(args.table)}
        if tables[args.table] is None:
            logger.error("未知表: %s（已知: %s）", args.table, list(AFFECTED_TABLES))
            return
    else:
        tables = AFFECTED_TABLES

    total = {"merged": 0, "skipped": 0, "errors": 0}
    for table, meta in tables.items():
        stats = consolidate_table(base, table, meta, dry_run=args.dry_run)
        total["merged"] += stats["merged"]
        total["skipped"] += stats["skipped"]
        total["errors"] += stats["errors"]
        logger.info(
            "%s: merged=%d skipped=%d errors=%d",
            table,
            stats["merged"],
            stats["skipped"],
            stats["errors"],
        )

    logger.info(
        "总计: merged=%d skipped=%d errors=%d",
        total["merged"],
        total["skipped"],
        total["errors"],
    )
    if args.dry_run:
        logger.info("（dry-run 模式，未执行任何写入）")


if __name__ == "__main__":
    main()
