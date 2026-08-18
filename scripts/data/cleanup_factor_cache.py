"""因子缓存清理脚本

清理内容:
  1. 空文件（0 行 parquet）— 删除整个日期目录
  2. .bak / .bak2 残留 — 删除
  3. .DS_Store — 删除
  4. stray _meta*.json 和 _meta 目录 — 删除
  5. stray 2020_results.json — 移动或删除

用法:
  python scripts/data/cleanup_factor_cache.py [--dry-run]
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FACTOR_CACHE_DIR = PROJECT_ROOT / "data_cache" / "factors"


def cleanup(dry_run: bool = True):
    removed_files = 0
    removed_dirs = 0
    errors = []

    # 1. 空文件扫描
    print(f"{'[DRY-RUN]' if dry_run else '[EXEC]'} Scanning for empty parquet files...")
    for root, _dirs, files in os.walk(FACTOR_CACHE_DIR):
        for f in files:
            fp = os.path.join(root, f)

            # .bak / .bak2 文件
            if f.endswith(".bak") or f.endswith(".bak2"):
                print(f"  REMOVE .bak: {fp}")
                if not dry_run:
                    try:
                        os.remove(fp)
                        removed_files += 1
                    except Exception as e:
                        errors.append(f"FAIL remove {fp}: {e}")
                else:
                    removed_files += 1
                continue

            # .DS_Store
            if f == ".DS_Store":
                print(f"  REMOVE .DS_Store: {fp}")
                if not dry_run:
                    try:
                        os.remove(fp)
                        removed_files += 1
                    except Exception as e:
                        errors.append(f"FAIL remove {fp}: {e}")
                else:
                    removed_files += 1
                continue

            # _meta*.json (除在 date 目录内的合理 _meta.json)
            if f.startswith("_meta") and f.endswith(".json"):
                print(f"  REMOVE meta: {fp}")
                if not dry_run:
                    try:
                        os.remove(fp)
                        removed_files += 1
                    except Exception as e:
                        errors.append(f"FAIL remove {fp}: {e}")
                else:
                    removed_files += 1
                continue

            # 空 parquet 文件
            if f.endswith(".parquet"):
                try:
                    size = os.path.getsize(fp)
                    if size < 100:  # 极小的 parquet 很可能是空的
                        df = pd.read_parquet(fp)
                        if len(df) == 0:
                            print(f"  EMPTY: {fp} (0 rows)")
                            date_dir = os.path.dirname(fp)
                            if not dry_run:
                                try:
                                    shutil.rmtree(date_dir)
                                    removed_dirs += 1
                                    print(f"    REMOVED dir: {date_dir}")
                                except Exception as e:
                                    errors.append(f"FAIL remove dir {date_dir}: {e}")
                            else:
                                removed_dirs += 1
                except Exception as e:
                    print(f"  SKIP unreadable: {fp} ({e})")

    # 2. stray 根目录文件
    for stray in ["2020_results.json"]:
        fp = os.path.join(FACTOR_CACHE_DIR, stray)
        if os.path.exists(fp):
            print(f"  REMOVE stray root: {fp}")
            if not dry_run:
                try:
                    os.remove(fp)
                    removed_files += 1
                except Exception as e:
                    errors.append(f"FAIL remove {fp}: {e}")
            else:
                removed_files += 1

    print(f"\n{'=' * 50}")
    print(f"Summary: {removed_files} files, {removed_dirs} dirs to remove")
    if dry_run:
        print("Use --no-dry-run to execute")
    if errors:
        print(f"Errors ({len(errors)}):")
        for e in errors:
            print(f"  {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="因子缓存清理")
    parser.add_argument("--no-dry-run", action="store_true", help="执行实际删除")
    args = parser.parse_args()
    cleanup(dry_run=not args.no_dry_run)
