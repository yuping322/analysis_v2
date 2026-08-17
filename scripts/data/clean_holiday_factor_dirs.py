"""清理节假日因子目录。

扫描 data_cache/factors/{year}/ 目录，删除没有对应 stock_daily 数据的目录。
节假日产生的因子目录是噪声数据（factor pipeline 按日历日写入，但股市不开盘）。

使用方法:
    uv run python3 scripts/data/clean_holiday_factor_dirs.py              # dry-run
    uv run python3 scripts/data/clean_holiday_factor_dirs.py --apply      # 实际删除
    uv run python3 scripts/data/clean_holiday_factor_dirs.py --year 2026  # 指定年份
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

FACTORS_ROOT = Path("data_cache/factors")
STOCK_ROOT = Path("data_cache/market_data/daily/stock_daily")


def find_holiday_dirs(
    factors_root: Path,
    stock_root: Path,
    year_filter: str | None = None,
) -> list[Path]:
    """返回所有节假日因子目录列表（有因子数据但无行情数据的日期）。"""
    to_delete: list[Path] = []
    total_size_mb = 0.0

    for year_dir in sorted(factors_root.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        if year_filter and year_dir.name != year_filter:
            continue

        for date_dir in sorted(year_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            date_str = date_dir.name

            # 检查 stock_daily 有没有这个日期的数据
            stock_path = stock_root / f"date={date_str}"
            if stock_path.exists():
                continue  # 有行情数据 -> 正常交易日

            # 检查因子目录是否真的包含 parquet 文件（排除空目录）
            parquet_files = list(date_dir.glob("*.parquet"))
            if not parquet_files:
                continue  # 空目录 -> 不处理

            # 计算大小
            size_mb = sum(f.stat().st_size for f in parquet_files) / 1024 / 1024
            total_size_mb += size_mb
            to_delete.append(date_dir)

    return to_delete


def main() -> None:
    parser = argparse.ArgumentParser(description="清理节假日因子目录")
    parser.add_argument("--apply", action="store_true", help="实际删除（不加则只预览）")
    parser.add_argument("--year", type=str, default=None, help="限定年份，如 2026")
    args = parser.parse_args()

    dirs = find_holiday_dirs(FACTORS_ROOT, STOCK_ROOT, args.year)
    total_size = sum(sum(f.stat().st_size for f in d.glob("*.parquet")) for d in dirs)

    print(f"发现 {len(dirs)} 个节假日因子目录，共 {total_size / 1024 / 1024:.1f}MB")
    print()

    for d in sorted(dirs):
        n_files = len(list(d.glob("*.parquet")))
        size_kb = sum(f.stat().st_size for f in d.glob("*.parquet")) / 1024
        print(f"  {d.name}  ({n_files} 文件, {size_kb:.0f}KB)")

    print()

    if not args.apply:
        print("DRY-RUN: 未做任何修改。加 --apply 执行删除。")
        return

    # 实际删除
    for d in sorted(dirs):
        shutil.rmtree(d)
        print(f"  已删除: {d}")

    print(f"\n✅ 清理完成，释放 {total_size / 1024 / 1024:.1f}MB")


if __name__ == "__main__":
    main()
