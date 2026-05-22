"""修复 2020 年因子数据 date 列类型

问题: 2020 年 factors.parquet 的 date 列是 datetime64[ns]，其他年份是 str
修复: 将 date 列统一转换为 str (YYYY-MM-DD)

用法:
  python scripts/data/fix_2020_date_dtype.py [--dry-run]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FACTOR_CACHE_DIR = PROJECT_ROOT / "data_cache" / "factors"


def fix_2020_date_dtype(dry_run: bool = True):
    base = os.path.join(FACTOR_CACHE_DIR, "2020")
    if not os.path.isdir(base):
        print("No 2020 directory found")
        return

    fixed = 0
    errors = []
    for date_dir in sorted(os.listdir(base)):
        date_path = os.path.join(base, date_dir)
        if not os.path.isdir(date_path):
            continue
        for f in os.listdir(date_path):
            if not f.endswith(".parquet"):
                continue
            fp = os.path.join(date_path, f)
            try:
                df = pd.read_parquet(fp)
                if "date" not in df.columns:
                    continue
                if df["date"].dtype == "object":
                    continue  # already str
                if dry_run:
                    print(f"  WOULD_FIX: {fp} (date dtype={df['date'].dtype})")
                    fixed += 1
                else:
                    df["date"] = df["date"].astype(str)
                    df.to_parquet(fp, index=False)
                    print(f"  FIXED: {fp}")
                    fixed += 1
            except Exception as e:
                errors.append(f"{fp}: {e}")

    print(f"\n{'='*50}")
    print(f"Fixed {fixed} files")
    if dry_run:
        print("Use --no-dry-run to execute")
    if errors:
        print(f"Errors ({len(errors)}):")
        for e in errors:
            print(f"  {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="修复 2020 因子 date 类型")
    parser.add_argument("--no-dry-run", action="store_true", help="执行实际修复")
    args = parser.parse_args()
    fix_2020_date_dtype(dry_run=not args.no_dry_run)
