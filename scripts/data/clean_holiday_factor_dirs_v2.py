"""清理节假日因子目录（v2，限定 2013+，含 2005 空目录）。

扫描 data_cache/factors/{year}/ 目录，删除:
  1. 非交易日目录（year >= 2013 且对应日期 stock_daily 不存在）
  2. 空文件目录（任何年份，如 2005-09-01/02 的 shape=(0, 1642) 占位）

2005 早期 stock_daily 完全缺失（用户确认 2013 前不解决），
2010-2012 stock_daily 全缺（同样不动）。
所以本脚本默认 min_year=2013，只对 2013+ 严格按 stock_daily 判断。

使用方法:
    uv run python3 scripts/data/clean_holiday_factor_dirs_v2.py --dry-run
    uv run python3 scripts/data/clean_holiday_factor_dirs_v2.py --apply
    uv run python3 scripts/data/clean_holiday_factor_dirs_v2.py --apply --year 2024
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

FACTORS_ROOT = Path("data_cache/factors")
STOCK_ROOT = Path("data_cache/market_data/daily/stock_daily")
MIN_YEAR_DEFAULT = 2013


def _parquet_rowcount(p: Path) -> int:
    try:
        import pyarrow.parquet as pq

        return pq.ParquetFile(p).metadata.num_rows
    except Exception:
        return -1


def find_targets(
    factors_root: Path,
    stock_root: Path,
    min_year: int,
    year_filter: str | None,
) -> tuple[list[Path], list[Path]]:
    """返回 (非交易日目录, 空文件目录)。"""
    holiday: list[Path] = []
    empty: list[Path] = []

    for year_dir in sorted(factors_root.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        year_int = int(year_dir.name)
        if year_filter and year_dir.name != year_filter:
            continue

        for date_dir in sorted(year_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            parquet_files = list(date_dir.glob("*.parquet"))
            if not parquet_files:
                continue

            all_empty = all(_parquet_rowcount(f) == 0 for f in parquet_files)
            if all_empty:
                empty.append(date_dir)
                continue

            if year_int < min_year:
                continue

            stock_path = stock_root / f"date={date_dir.name}"
            if stock_path.exists():
                continue
            holiday.append(date_dir)

    return holiday, empty


def main() -> None:
    parser = argparse.ArgumentParser(description="清理节假日因子目录（v2）")
    parser.add_argument("--apply", action="store_true", help="实际删除")
    parser.add_argument("--year", type=str, default=None, help="限定年份")
    parser.add_argument(
        "--min-year",
        type=int,
        default=MIN_YEAR_DEFAULT,
        help=f"stock_daily 判断下限（默认 {MIN_YEAR_DEFAULT}）",
    )
    args = parser.parse_args()

    holiday, empty = find_targets(FACTORS_ROOT, STOCK_ROOT, args.min_year, args.year)

    def total_size(items: list[Path]) -> int:
        return sum(sum(f.stat().st_size for f in d.glob("*.parquet")) for d in items)

    h_sz = total_size(holiday)
    e_sz = total_size(empty)

    print(
        f"节假日目录: {len(holiday)} 个, {h_sz / 1024 / 1024:.1f}MB "
        f"(min_year={args.min_year})"
    )
    for d in holiday:
        n = len(list(d.glob("*.parquet")))
        sz = sum(f.stat().st_size for f in d.glob("*.parquet")) / 1024
        print(f"  {d.name}  ({n} files, {sz:.0f}KB)")
    print()
    print(f"空文件目录: {len(empty)} 个, {e_sz / 1024 / 1024:.1f}MB")
    for d in empty:
        n = len(list(d.glob("*.parquet")))
        print(f"  {d.name}  ({n} files)")
    print()

    if not args.apply:
        print("DRY-RUN: 未做任何修改。加 --apply 执行删除。")
        return

    for d in holiday + empty:
        shutil.rmtree(d)
    print(
        f"✅ 已删除 {len(holiday)} 个节假日目录 + "
        f"{len(empty)} 个空目录，释放 {(h_sz + e_sz) / 1024 / 1024:.1f}MB"
    )


if __name__ == "__main__":
    main()
