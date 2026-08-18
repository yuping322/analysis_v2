"""一次性脚本：物理修复 daily_basic 表 date 列全 NaN 的历史 partition。

Bug 现场：
  - 5996 个 partition (`date=*`) 在 2026-07-24 之前的写入侧 bug 导致
    date 列 100% NaT（schema numeric date32[day]，但值全是 None）。
  - 下游 compute_derived_columns.py 的 SQL `LEFT JOIN ... ON db.symbol = sv.symbol
    AND db.date = sv.date` 永远 join 失败，stages 失效。
  - 后续向 stock_valuation 反填 dv_ratio/dv_ttm 的脚本
    (scripts/data/backfill_dv_from_daily_basic.py) 已经"知道"这个 bug，
    早期实现里靠"从 partition 路径提取日期反填"绕开。

修复策略（与 backfill_dv 脚本一致）：
  并行 IO 读 5996 个 partition，从 `date=YYYY-MM-DD/data.parquet` 路径
  提取 partition_date 字符串，反填回 date 列，原地写回（atomic write）。

  只处理 date 列全空的 partition；其他 partition 不动，避免无意义 IO。

用法：
  uv run python3 scripts/data/fix_daily_basic_date.py --dry-run
  uv run python3 scripts/data/fix_daily_basic_date.py
  uv run python3 scripts/data/fix_daily_basic_date.py --limit 100  # 先试 100
"""

from __future__ import annotations

import argparse
import glob
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("fix_daily_basic_date")

TABLE = "daily_basic"
PARTITION_KEY = "date"


def fix_one(fp: str) -> dict:
    """读单个 partition，反填 date 列，原子写回。

    Returns:
        dict with keys: path, action (skipped|fixed|error), rows
    """
    fp = Path(fp)
    try:
        pf = pq.ParquetFile(fp)
        cols = pf.schema_arrow.names
        if PARTITION_KEY not in cols:
            return {"path": str(fp), "action": "skipped", "reason": "no date col"}

        table = pf.read()
        date_arr = table.column(PARTITION_KEY).to_pylist()
        nan_count = sum(1 for v in date_arr if v is None)
        total = len(date_arr)

        # 从 partition 路径提取 partition_date
        # path: data_cache/market_data/daily/daily_basic/date=2026-07-22/data.parquet
        partition_dir = fp.parent.name
        if "=" not in partition_dir:
            return {"path": str(fp), "action": "error", "reason": "bad partition dir"}
        partition_value = partition_dir.split("=", 1)[1]

        if nan_count == 0:
            return {
                "path": str(fp),
                "action": "skipped",
                "reason": "date already filled",
                "rows": total,
            }
        if nan_count != total:
            # Partial NaN — also fill them, but log
            logger.warning(
                "%s: partial date NaN %d/%d —填充所有 NaT 为 partition_value=%s",
                fp,
                nan_count,
                total,
                partition_value,
            )

        parsed_date = pd.to_datetime(partition_value).date()
        new_date_arr = pa.array([parsed_date] * total, type=pa.date32())

        # Replace the date column
        col_idx = table.column_names.index(PARTITION_KEY)
        # Build a new Table with the date column replaced
        new_cols = []
        for i, _name in enumerate(table.column_names):
            if i == col_idx:
                new_cols.append(new_date_arr)
            else:
                new_cols.append(table.column(i))
        new_table = pa.Table.from_arrays(new_cols, names=table.column_names)

        # Atomic write: tmp file → rename
        tmp_fp = fp.with_suffix(".tmp")
        pq.write_table(new_table, tmp_fp, compression="snappy")
        tmp_fp.replace(fp)

        return {
            "path": str(fp),
            "action": "fixed",
            "rows": total,
            "partition": partition_value,
        }
    except Exception as e:
        return {"path": str(fp), "action": "error", "reason": str(e)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--start", default="2000-01-01")
    parser.add_argument("--end", default="2099-12-31")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    files = sorted(
        f
        for f in glob.glob(
            "data_cache/market_data/daily/daily_basic/date=*/data.parquet"
        )
        if args.start <= Path(f).parent.name.split("=", 1)[1] <= args.end
    )
    if args.limit > 0:
        files = files[: args.limit]
    print(f"partitions found: {len(files)}")
    if not files:
        print("no files to process")
        return 0

    if args.dry_run:
        print("DRY-RUN: scanning date NaN% per partition")
        # Just scan
        sample_step = max(1, len(files) // 20)
        nan_total = 0
        sample_count = 0
        for fp in files[::sample_step]:
            try:
                t = pq.ParquetFile(fp).read()
                if PARTITION_KEY not in t.column_names:
                    continue
                col = t.column(PARTITION_KEY).to_pylist()
                n_nan = sum(1 for v in col if v is None)
                if n_nan > 0:
                    nan_total += 1
                sample_count += 1
            except Exception as e:
                print(f"  {fp}: scan error {e}")
        print(f"  scanned {sample_count} samples, {nan_total} have NaN (any)")
        return 0

    print(f"fixing {len(files)} partitions with {args.workers} workers...")
    t0 = time.time()
    fixed = 0
    skipped = 0
    errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fix_one, f): f for f in files}
        done = 0
        for fut in as_completed(futs):
            r = fut.result()
            done += 1
            action = r["action"]
            if action == "fixed":
                fixed += 1
            elif action == "skipped":
                skipped += 1
            else:
                errors += 1
                logger.error("error: %s", r)
            if done % 500 == 0:
                print(
                    f"  {done}/{len(files)} (fixed={fixed}, skipped={skipped}, errors={errors}, t={time.time() - t0:.0f}s)"
                )

    print()
    print(f"DONE: {done} partitions in {time.time() - t0:.0f}s")
    print(f"  fixed:   {fixed}")
    print(f"  skipped: {skipped}")
    print(f"  errors:  {errors}")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
