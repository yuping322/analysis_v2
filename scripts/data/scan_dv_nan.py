"""快速评估 stock_valuation 表中 dv_ratio/dv_ttm 的缺失情况（并行 IO）。

绕过 StoreManager 逐分区 read 的开销，直接用 pyarrow 单文件读 + 并行。

仅 dry-run 评估，不写数据。
"""

from __future__ import annotations

import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd


def scan_one(parquet_path: str, cols: list[str]) -> tuple[int, dict[str, int]]:
    try:
        df = pd.read_parquet(parquet_path, columns=[*cols, "symbol"])
    except Exception:
        return 0, dict.fromkeys(cols, 0)
    n = len(df)
    nans = {c: int(df[c].isna().sum()) for c in cols if c in df.columns}
    return n, nans


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2013-01-04")
    parser.add_argument("--end", default="2026-07-22")
    parser.add_argument("--table", default="stock_valuation")
    parser.add_argument("--cols", nargs="+", default=["dv_ratio", "dv_ttm"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    base = Path(f"data_cache/market_data/daily/{args.table}")
    if not base.exists():
        print(f"Error: {base} not found")
        return 1

    parts = sorted(
        p
        for p in glob.glob(str(base / "date=*"))
        if args.start <= Path(p).name.split("=", 1)[1] <= args.end
    )
    print(f"{args.table}: {len(parts)} partitions in [{args.start}, {args.end}]")
    print(f"Scanning columns: {args.cols}, workers={args.workers}")
    print()

    cols = args.cols
    total_rows = 0
    total_nan = dict.fromkeys(cols, 0)
    missing_col_parts = dict.fromkeys(cols, 0)
    empty_parts = 0
    files = [os.path.join(p, "data.parquet") for p in parts]

    from time import time

    t0 = time()
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(scan_one, f, cols): f for f in files}
        for fut in as_completed(futures):
            completed += 1
            n, nans = fut.result()
            if n == 0:
                empty_parts += 1
            total_rows += n
            for c in cols:
                if c not in nans:
                    missing_col_parts[c] += 1
                else:
                    total_nan[c] += nans[c]
            if completed % 500 == 0:
                print(f"  {completed}/{len(files)}  ({time() - t0:.0f}s)")

    print()
    print(f"== {args.table} scan done in {time() - t0:.0f}s ==")
    print(f"partitions scanned : {len(files)}")
    print(f"empty partitions   : {empty_parts}")
    print(f"total rows         : {total_rows:,}")
    for c in cols:
        rn = total_rows - total_nan[c] if total_rows else 0
        print(f"-- {c} --")
        print(f"  missing col partitions: {missing_col_parts[c]}/{len(files)}")
        print(
            f"  total NaN cells      : {total_nan[c]:,} ({total_nan[c] / max(total_rows, 1) * 100:.1f}%)"
        )
        print(f"  non-NaN cells        : {rn:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
