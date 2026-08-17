#!/usr/bin/env python3
"""清理非交易日因子目录（节假日脏数据）

问题：2017-2025 每年因子目录里多 16-20 个非交易日（春节、国庆、元旦等），
      因子值是从前一交易日复制的，是脏数据。
修复：把所有数值列设为 NaN，并加 is_trading_day=False 标记（不删目录）。

用法:
    uv run python3 scripts/fix/clean_non_trading_factors.py --dry-run
    uv run python3 scripts/fix/clean_non_trading_factors.py --apply
    uv run python3 scripts/fix/clean_non_trading_factors.py --year 2024 --apply
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_CACHE = PROJECT_ROOT / "data_cache"
FACTORS_ROOT = DATA_CACHE / "factors"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_trading_calendar() -> set[str]:
    cal_path = (
        DATA_CACHE
        / "market_data"
        / "meta"
        / "trading_calendar"
        / "trading_calendar.parquet"
    )
    df = pd.read_parquet(cal_path)
    df["cal_date"] = pd.to_datetime(df["cal_date"])
    return set(df["cal_date"].dt.strftime("%Y-%m-%d"))


def find_non_trading_dirs(trade_days: set[str]) -> list[Path]:
    """只看 factors/YYYY/YYYY-MM-DD/ 3 层结构，排除 consolidated_v3 等评估目录。"""
    non_trading = []
    for year_dir in sorted(FACTORS_ROOT.glob("*/")):
        if not (year_dir.name.isdigit() and len(year_dir.name) == 4):
            continue
        for date_dir in sorted(year_dir.glob("*/")):
            try:
                datetime.strptime(date_dir.name, "%Y-%m-%d")
            except ValueError:
                continue
            if date_dir.name not in trade_days and list(date_dir.glob("*.parquet")):
                non_trading.append(date_dir)
    return non_trading


def clean_one_dir(date_dir: Path, dry_run: bool = True) -> tuple[int, int]:
    """清理一个目录下的所有 parquet：数值列 → NaN + 加 is_trading_day=False。

    Returns:
        (n_files, n_rows)
    """
    parquet_files = [
        f for f in date_dir.glob("*.parquet") if not f.name.startswith(".")
    ]
    if not parquet_files:
        return 0, 0

    n_files = 0
    n_rows = 0
    for f in parquet_files:
        try:
            df = pd.read_parquet(f)
        except Exception as e:
            logger.warning(f"  skip {f.name}: {e}")
            continue

        numeric_cols = df.select_dtypes(include="number").columns
        n_cells_with_value = (
            int(df[numeric_cols].notna().sum().sum()) if len(numeric_cols) else 0
        )

        if not dry_run:
            for c in numeric_cols:
                df[c] = float("nan")
            if "is_trading_day" not in df.columns:
                df["is_trading_day"] = False
            df["_cleaned_at"] = pd.Timestamp.now().isoformat()
            df.to_parquet(f, index=False)

        n_files += 1
        n_rows += len(df)
        logger.debug(
            f"  {'[DRY]' if dry_run else '[APPLY]'} "
            f"{date_dir.parent.name}/{date_dir.name}/{f.name}: "
            f"{len(df)}r x {len(df.columns)}c, {n_cells_with_value} numeric cells"
        )

    return n_files, n_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--year", type=int, default=None)
    parser.add_argument("--max-dirs", type=int, default=None)
    args = parser.parse_args()

    dry_run = not args.apply
    if dry_run:
        logger.info("DRY RUN 模式（加 --apply 才会真正写入）")
    else:
        logger.info("APPLY 模式（会修改 parquet 内容）")

    trade_days = load_trading_calendar()
    logger.info(f"交易日历: {len(trade_days)} 天")

    non_trading = find_non_trading_dirs(trade_days)
    if args.year:
        non_trading = [d for d in non_trading if d.parent.name == str(args.year)]
    if args.max_dirs:
        non_trading = non_trading[: args.max_dirs]

    logger.info(f"非交易日因子目录数: {len(non_trading)}")

    year_count: dict[str, int] = {}
    for d in non_trading:
        year_count[d.parent.name] = year_count.get(d.parent.name, 0) + 1
    for y in sorted(year_count.keys()):
        logger.info(f"  {y}: {year_count[y]} 个非交易日")

    if not non_trading:
        logger.info("没有需要清理的目录")
        return

    total_files = total_rows = 0
    for d in non_trading:
        n_files, n_rows = clean_one_dir(d, dry_run=dry_run)
        total_files += n_files
        total_rows += n_rows
        if not dry_run and n_files > 0:
            logger.info(f"  OK cleaned {d.parent.name}/{d.name}: {n_files} files")

    logger.info(
        f"总计: {len(non_trading)} 目录, {total_files} parquet, {total_rows} 行"
    )
    if dry_run:
        logger.info("(DRY RUN，未修改)")


if __name__ == "__main__":
    main()
