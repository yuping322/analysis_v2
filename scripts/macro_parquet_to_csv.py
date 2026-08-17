#!/usr/bin/env python3
"""
将传统 day-per-file 格式的宏观因子 parquet 转为 CSV。

用法:
    uv run python scripts/macro_parquet_to_csv.py <日期或文件路径> [输出目录]

示例:
    # 查看单个文件
    uv run python scripts/macro_parquet_to_csv.py data_cache/temp/macro_factors/by_date/2026/2026-05-08/macro_factors.parquet

    # 查看某一天的
    uv run python scripts/macro_parquet_to_csv.py 2026-05-08

    # 查看一段时间范围，输出到文件
    uv run python scripts/macro_parquet_to_csv.py 2026-01-01 2026-01-10 --output /tmp/macro_2026.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "macro_factors" / "by_date"


def read_single_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def read_date(date_str: str) -> pd.DataFrame:
    """Read a single date's parquet"""
    year = date_str[:4]
    path = DEFAULT_DIR / year / date_str / "macro_factors.parquet"
    if not path.exists():
        print(f"[ERR] File not found: {path}")
        sys.exit(1)
    return read_single_parquet(path)


def read_date_range(start: str, end: str) -> pd.DataFrame:
    """Read all dates in range and combine"""
    all_dates = sorted(
        p.name for p in (DEFAULT_DIR / start[:4]).iterdir() if p.is_dir()
    )
    selected = [d for d in all_dates if start <= d <= end]
    if not selected:
        print(f"[ERR] No dates found in range {start} ~ {end}")
        sys.exit(1)
    frames = []
    for dt in selected:
        path = DEFAULT_DIR / dt[:4] / dt / "macro_factors.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            frames.append(df)
    if not frames:
        print("[ERR] No data files found")
        sys.exit(1)
    result = pd.concat(frames, ignore_index=True)
    # Drop rows where all factor columns are NaN
    factor_cols = [c for c in result.columns if c not in ("date", "symbol")]
    return result.dropna(subset=factor_cols, how="all")


def main():
    parser = argparse.ArgumentParser(description="Convert macro factor parquet to CSV")
    parser.add_argument(
        "input", nargs="?", help="Parquet file path or date (YYYY-MM-DD)"
    )
    parser.add_argument("end_date", nargs="?", help="End date for range (YYYY-MM-DD)")
    parser.add_argument("--output", "-o", default=None, help="Output CSV path")
    args = parser.parse_args()

    if args.input and args.input.endswith(".parquet"):
        df = read_single_parquet(Path(args.input))
    elif args.input and args.end_date:
        df = read_date_range(args.input, args.end_date)
    elif args.input and len(args.input) == 10 and args.input[4] == "-":
        df = read_date(args.input)
    else:
        # Default: show latest date
        years = sorted(DEFAULT_DIR.iterdir(), reverse=True)
        if not years:
            print(f"[ERR] No data found in {DEFAULT_DIR}")
            sys.exit(1)
        latest_year = (
            sorted(years[0].iterdir(), reverse=True)[0].name
            if years[0].is_dir()
            else None
        )
        if latest_year:
            df = read_date(latest_year)
        else:
            print("[ERR] No data found")
            sys.exit(1)

    if args.output:
        df.to_csv(args.output, index=False, float_format="%.6f")
        print(f"[OK] Written: {args.output} ({len(df)} rows)")
    else:
        print(df.to_string(index=False))
        print(f"\n[INFO] {len(df)} rows, {len(df.columns)} columns")


if __name__ == "__main__":
    main()
