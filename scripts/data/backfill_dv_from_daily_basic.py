"""快速 backfill stock_valuation.dv_ratio / dv_ttm from daily_basic。

并行 IO，绕过 StoreManager 逐分区 read 的串行开销。

策略：
  1. 并行读 daily_basic 全量 (symbol, date, dv_ratio, dv_ttm)
  2. 并行读 stock_valuation 全量 (所有列 — 因为后续 upsert_write 需要全行)
  3. merge on (symbol, date)：仅对 stock_valuation 当前 NaN 的行 fill
  4. 按 partition 写回（用 StoreManager.upsert_write 保留 schema consistency）

用法:
  uv run python3 scripts/data/backfill_dv_from_daily_basic.py --dry-run
  uv run python3 scripts/data/backfill_dv_from_daily_basic.py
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.core.store.manager import StoreManager
from analysis_v2.schemas import TABLES

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("backfill_dv")

TARGET_TABLE = "stock_valuation"
SOURCE_TABLE = "daily_basic"
TARGET_COLS = ["dv_ratio", "dv_ttm"]
SOURCE_COLS = ["dv_ratio", "dv_ttm"]  # daily_basic 同名


def read_dv(f: str) -> pd.DataFrame | None:
    """读 daily_basic 一行；用 partition 路径补/修正 date 字段。

    daily_basic 的 date 列在某些 partition 全是 None（写入 bug），
    不能直接 merge；从 partition 路径提取 partition date 反填。
    """
    try:
        df = pd.read_parquet(f, columns=[*SOURCE_COLS, "symbol"])
    except Exception:
        return None
    if df is None or df.empty:
        return None
    # partition name → date
    date_str = Path(f).parent.name.split("=", 1)[1]
    df["date"] = pd.to_datetime(date_str)
    return df[["symbol", "date", *SOURCE_COLS]]


def read_sv(f: str) -> pd.DataFrame | None:
    """读 stock_valuation 全列；用 partition 路径补/修正 date 字段。

    早期 backfill 的 stock_valuation 分区没有 date 列（schema 漂移），
    读取时缺失列会 fail。需 try with columns，回退到读全列再补 date。
    """
    try:
        df = pd.read_parquet(f)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    date_str = Path(f).parent.name.split("=", 1)[1]
    df["date"] = pd.to_datetime(date_str)
    return df


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--start", default="2013-01-04")
    parser.add_argument("--end", default="2026-07-22")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="只处理前 N 个 partition (0 = no limit，用于试跑)",
    )
    args = parser.parse_args()

    db_files = sorted(
        f
        for f in glob.glob(
            "data_cache/market_data/daily/daily_basic/date=*/data.parquet"
        )
        if args.start <= Path(f).parent.name.split("=", 1)[1] <= args.end
    )
    sv_files = sorted(
        f
        for f in glob.glob(
            f"data_cache/market_data/daily/{TARGET_TABLE}/date=*/data.parquet"
        )
        if args.start <= Path(f).parent.name.split("=", 1)[1] <= args.end
    )
    if args.limit > 0:
        # 试跑：从有 daily_basic 数据的最早 date 开始，处理 limit 个 sv partitions
        # (sv 早期 2013-2017 没 daily_basic 数据，没法 backfill)
        db_dates = {Path(f).parent.name for f in db_files}
        sv_in_db_range = [f for f in sv_files if Path(f).parent.name in db_dates]
        sv_in_db_range = sv_in_db_range[: args.limit]
        keep_dates = {Path(f).parent.name for f in sv_in_db_range}
        sv_files = sv_in_db_range
        db_files = [f for f in db_files if Path(f).parent.name in keep_dates]
    print(f"daily_basic files: {len(db_files)}")
    print(f"stock_valuation files: {len(sv_files)}")

    if not db_files:
        print("Error: no daily_basic files")
        return 1
    if not sv_files:
        print("Error: no stock_valuation files")
        return 1

    # ---- step 1: 并行读 daily_basic 仅必需列 ----
    print(f"\n[1/3] loading daily_basic ({args.workers} workers)...")
    t = time.time()
    db_chunks: list[pd.DataFrame] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(read_dv, f): f for f in db_files}
        done = 0
        for fut in as_completed(futs):
            done += 1
            d = fut.result()
            if d is not None and not d.empty:
                db_chunks.append(d)
            if done % 500 == 0:
                print(f"  {done}/{len(db_files)} ({time.time() - t:.0f}s)")
    db = pd.concat(db_chunks, ignore_index=True)
    del db_chunks
    db["date"] = pd.to_datetime(db["date"])
    print(
        f"  daily_basic: {len(db):,} rows, dv_ratio non-nan={db['dv_ratio'].notna().sum():,}, dv_ttm non-nan={db['dv_ttm'].notna().sum():,}  ({time.time() - t:.0f}s)"
    )

    # ---- step 2: 并行读 stock_valuation 全 ----
    print(f"\n[2/3] loading stock_valuation ({args.workers} workers)...")
    t = time.time()
    sv_chunks: list[pd.DataFrame] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(read_sv, f): f for f in sv_files}
        done = 0
        for fut in as_completed(futs):
            done += 1
            d = fut.result()
            if d is not None and not d.empty:
                sv_chunks.append(d)
            if done % 500 == 0:
                print(f"  {done}/{len(sv_files)} ({time.time() - t:.0f}s)")
    sv = pd.concat(sv_chunks, ignore_index=True)
    del sv_chunks
    sv["date"] = pd.to_datetime(sv["date"])
    print(f"  stock_valuation: {len(sv):,} rows ({time.time() - t:.0f}s)")

    # ---- step 3: union merge（不只是 fillna，要新增缺失的 symbol 行）----
    # stock_valuation 在很多 partition 只有几行甚至 1 行（早期 backfill 写入失败），
    # 而 daily_basic 在同日有完整 5500 行。仅 fillna 不会新增行，所以需要
    # outer merge 把 daily_basic 里的 (symbol, date) 行 union 进 sv，并把 dv_ratio/dv_ttm
    # 字段从 db 反填；其他 stock_valuation 列保留为 NaN，留给后续 data sync 重拉补全。
    print("\n[3/3] outer-merge (union rows + fill dv_ratio/dv_ttm)...")
    n_filled_total = 0
    n_new_rows = 0
    n_nan_before = {c: int(sv[c].isna().sum()) for c in TARGET_COLS if c in sv.columns}
    n_sv_rows_before = len(sv)
    print(f"  before merge: sv_rows={n_sv_rows_before:,}, sv nan={n_nan_before}")

    db_sub = db.rename(columns={c: f"{c}_src" for c in SOURCE_COLS})[
        ["symbol", "date"] + [f"{c}_src" for c in SOURCE_COLS]
    ]
    # outer merge: sv 缺失的 (symbol, date) 行从 db 引入；同时引入 _src 列用于 fillna
    merged = sv.merge(db_sub, on=["symbol", "date"], how="outer")
    n_db_rows_added = len(merged) - n_sv_rows_before

    for c in TARGET_COLS:
        if c not in merged.columns:
            logger.warning("%s 不在 merge 结果列中，跳过", c)
            continue
        src = f"{c}_src"
        if src not in merged.columns:
            continue
        # 三类行：
        # 1) sv 已有 c 值：保留 sv[c]，丢弃 src
        # 2) sv c 是 NaN，db src 有值：从 src 填
        # 3) sv c 是 NaN，db src 也 NaN：留 NaN
        # 4) 新增行（sv 没有此 symbol/date）：用 src 填 c
        fill_mask = merged[c].isna() & merged[src].notna()
        n_fill = int(fill_mask.sum())
        merged.loc[fill_mask, c] = merged.loc[fill_mask, src]
        n_filled_total += n_fill
        print(f"  {c}: filled {n_fill:,} cells")
    # 删除 _src 列
    merged = merged.drop(
        columns=[f"{c}_src" for c in SOURCE_COLS if f"{c}_src" in merged.columns]
    )
    sv = merged
    n_new_rows = len(sv) - n_sv_rows_before
    n_nan_after = {c: int(sv[c].isna().sum()) for c in TARGET_COLS if c in sv.columns}
    print(
        f"  after merge: sv_rows={len(sv):,} (+{n_new_rows:,} new rows from daily_basic)"
    )
    print(f"  after merge: sv nan={n_nan_after}")
    print(f"  total dv cells filled: {n_filled_total:,}")

    if args.dry_run:
        print("\n[DRY-RUN] no data written")
        return 0
    if n_filled_total == 0:
        print("\nNo fills needed — schema already complete")
        return 0

    # ---- step 4: 由 sv 重新写回（按 partition upsert_write）----
    print("\n[4/4] writing back to partitions...")
    t = time.time()
    manager = StoreManager(MARKET_DATA_DIR, table_registry=TABLES)
    n_partitions = 0
    affected_partitions_set = set()
    for partition, df_part in sv.groupby("date"):
        if hasattr(partition, "strftime"):
            partition_str = partition.strftime("%Y-%m-%d")
        else:
            partition_str = pd.Timestamp(partition).strftime("%Y-%m-%d")

        # 只有该 partition 真的有 dv_ratio/dv_ttm 的更新才写
        # 简化起见，全写回；时间可接受
        manager.upsert_write(TARGET_TABLE, df_part, partition_value=partition_str)
        n_partitions += 1
        affected_partitions_set.add(partition_str)
        if n_partitions % 500 == 0:
            print(f"  written {n_partitions}/{len(sv_files)} ({time.time() - t:.0f}s)")
    print(
        f"\nALL DONE: {n_partitions} partitions updated, {n_filled_total:,} cells filled, {time.time() - t:.0f}s for write"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
