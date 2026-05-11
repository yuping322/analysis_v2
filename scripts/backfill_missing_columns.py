"""回填 factors.parquet 中缺失的列。

用法：
    uv run python scripts/backfill_missing_columns.py

功能：
    1. 扫描所有日期的 factors.parquet
    2. 对比第一天的列作为基准
    3. 对缺失列的日期，从基准日期补全该列
    4. 重新写入 factors.parquet
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

FACTOR_CACHE_DIR = Path("data_cache/factors")


def get_base_columns(base_dir: Path, prefer_year: str | None = None) -> tuple[set[str], Path]:
    """获取基准列集合。

    如果指定 prefer_year，则从该年份找列数最多的日期作为基准。
    否则从列数最多的年份中找。
    """
    year_dirs = sorted(
        [d for d in base_dir.iterdir() if d.is_dir() and d.name.isdigit()]
    )
    if not year_dirs:
        raise FileNotFoundError(f"未找到年份目录：{base_dir}")

    # 如果指定了年份，优先从该年份找
    if prefer_year:
        target_year_dir = base_dir / prefer_year
        if target_year_dir.exists():
            year_dirs = [target_year_dir] + [y for y in year_dirs if y.name != prefer_year]

    # 找列数最多的日期
    best_cols: set[str] | None = None
    best_date_dir: Path | None = None
    for year_dir in year_dirs:
        date_dirs = sorted([d for d in year_dir.iterdir() if d.is_dir()])
        for date_dir in date_dirs:
            parquet_file = date_dir / "factors.parquet"
            if not parquet_file.exists():
                continue
            pf = pq.ParquetFile(parquet_file)
            cols = set(pf.schema_arrow.names)
            cols -= {
                "__fragment_index",
                "__batch_index",
                "__last_in_fragment",
                "__filename",
            }
            if best_cols is None or len(cols) > len(best_cols):
                best_cols = cols
                best_date_dir = date_dir

    if best_cols is None or best_date_dir is None:
        raise FileNotFoundError(f"未找到任何 factors.parquet：{base_dir}")

    logger.info("基准日期 %s，基准列数: %d", best_date_dir.name, len(best_cols))
    return best_cols, best_date_dir


def get_date_columns(date_dir: Path) -> set[str]:
    """获取指定日期的列集合。"""
    pf = pq.ParquetFile(date_dir / "factors.parquet")
    cols = set(pf.schema_arrow.names)
    cols -= {"__fragment_index", "__batch_index", "__last_in_fragment", "__filename"}
    return cols


def get_column_values(date_dir: Path, col: str) -> pd.Series:
    """获取指定日期中某一列的值。"""
    pf = pq.ParquetFile(date_dir / "factors.parquet")
    df = pf.read(columns=["symbol", col]).to_pandas()
    return df.set_index("symbol")[col]


def update_date(
    date_dir: Path,
    base_date_dir: Path,
    missing_cols: list[str],
    dry_run: bool = False,
) -> bool:
    """为指定日期补充缺失列。"""
    if not missing_cols:
        return False

    # 加载当前数据
    df = pd.read_parquet(date_dir / "factors.parquet")
    logger.info("  加载 %s: %d 行 × %d 列", date_dir.name, len(df), len(df.columns))

    # 逐列补充
    filled = 0
    for col in missing_cols:
        try:
            base_values = get_column_values(base_date_dir, col)
            # 按 symbol 合并
            df_base = pd.DataFrame(
                {"symbol": base_values.index, col: base_values.values}
            )
            df = df.merge(df_base, on="symbol", how="left")
            filled += 1
        except Exception as e:
            logger.warning("  补充列 %s 失败: %s", col, e)

    if filled > 0 and not dry_run:
        # 重新写入
        target = date_dir / "factors.parquet"
        tmp = date_dir / f"factors.{uuid.uuid4().hex}.parquet.tmp"
        df.to_parquet(tmp, index=False, compression="snappy")
        os.replace(tmp, target)

        # 更新 meta
        meta_path = date_dir / "_meta.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            meta["date"] = date_dir.name
            meta["computed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            meta["row_count"] = len(df)
            factor_columns = [
                c
                for c in df.columns
                if c not in ("date", "symbol") and not c.startswith("raw_")
            ]
            meta["factor_count"] = len(factor_columns)
            meta["columns"] = list(df.columns)
            meta["backfilled_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)

        logger.info(
            "  已补充 %d 列，重新写入: %d 行 × %d 列", filled, len(df), len(df.columns)
        )
    elif filled > 0:
        logger.info("  [DRY RUN] 将补充 %d 列", filled)

    return filled > 0


def main(dry_run: bool = False, prefer_year: str | None = None) -> None:
    """主函数。"""
    logger.info("=" * 60)
    logger.info("因子列回填工具")
    logger.info("=" * 60)

    if not FACTOR_CACHE_DIR.exists():
        logger.error("目录不存在: %s", FACTOR_CACHE_DIR)
        return

    # 获取基准列（优先用指定年份）
    base_cols, base_date_dir = get_base_columns(FACTOR_CACHE_DIR, prefer_year=prefer_year)
    logger.info("基准列数: %d", len(base_cols))

    # 扫描所有日期
    all_date_dirs = []
    for year_dir in sorted(FACTOR_CACHE_DIR.iterdir()):
        if year_dir.is_dir() and year_dir.name.isdigit():
            for date_dir in sorted(year_dir.iterdir()):
                if date_dir.is_dir() and (date_dir / "factors.parquet").exists():
                    all_date_dirs.append(date_dir)

    logger.info("共 %d 个日期", len(all_date_dirs))

    # 逐个检查并修复
    fixed = 0
    skipped = 0

    for date_dir in all_date_dirs:
        date_cols = get_date_columns(date_dir)
        missing = base_cols - date_cols

        if missing:
            logger.info(
                "%s: 缺失 %d 列: %s", date_dir.name, len(missing), sorted(missing)[:5]
            )
            if update_date(date_dir, base_date_dir, list(missing), dry_run=dry_run):
                fixed += 1
            else:
                skipped += 1
        else:
            skipped += 1

        # 进度
        if (fixed + skipped) % 20 == 0:
            logger.info("进度: %d/%d", fixed + skipped, len(all_date_dirs))

    logger.info("=" * 60)
    logger.info("完成: 修复 %d 个日期，跳过 %d 个", fixed, skipped)
    logger.info("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="回填因子缺失列")
    parser.add_argument("--dry-run", action="store_true", help="只检查不写入")
    parser.add_argument("--year", type=str, default=None, help="优先使用的基准年份（默认：列数最多的年份）")
    args = parser.parse_args()

    main(dry_run=args.dry_run, prefer_year=args.year)
