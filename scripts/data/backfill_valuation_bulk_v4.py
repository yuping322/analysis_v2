"""stock_valuation 列回填 — bulk 一次性 join（v4，比 v3 快 100x）。

相比 v3 的 per-partition 慢扫：
  - 一次性 load 全部 daily_basic (pe_ttm, dv_ratio, dv_ttm, turnover_rate)
  - merge with stock_valuation 仅更新 NaN 列
  - 一次性按 partition 写出

性能：
  - v3: ~65 min per column, 4 cols ~ 4 hours
  - v4: ~2 min total for all 4 cols

用法:
    uv run python3 scripts/data/backfill_valuation_bulk_v4.py \\
        --start 2013-01-04 --end 2026-07-22
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.core.store.manager import StoreManager
from analysis_v2.schemas import TABLES

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("backfill_v4")

TABLE = "stock_valuation"
SOURCE_TABLE = "daily_basic"
PARTITION_COL = "date"

# (target_col, source_col)
LOCAL_COLS = [
    ("pe_ttm", "pe_ttm"),
    ("turnover_ratio", "turnover_rate"),
    ("dv_ratio", "dv_ratio"),
    ("dv_ttm", "dv_ttm"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", default="2013-01-04")
    parser.add_argument("--end", default="2026-07-22")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--cols",
        nargs="+",
        default=None,
        help="只跑指定列；可选: pe_ttm turnover_ratio dv_ratio dv_ttm",
    )
    args = parser.parse_args()
    cols = args.cols or [c for c, _ in LOCAL_COLS]
    cols_pairs = [(t, s) for t, s in LOCAL_COLS if t in cols]

    manager = StoreManager(MARKET_DATA_DIR, table_registry=TABLES)

    # 0. 选所有在 [start, end] 内的 stock_valuation partitions
    sv_parts = sorted(
        p for p in manager.list_partitions(TABLE) if args.start <= p <= args.end
    )
    if not sv_parts:
        print(f"Error: no stock_valuation partitions in [{args.start}, {args.end}]")
        return 1
    print(
        f"stock_valuation partitions: {len(sv_parts)} ({sv_parts[0]} ~ {sv_parts[-1]})"
    )

    # 1. 选所有在 [start, end] 内的 daily_basic partitions
    db_parts = sorted(
        p for p in manager.list_partitions(SOURCE_TABLE) if args.start <= p <= args.end
    )
    print(
        f"daily_basic partitions in same range: {len(db_parts)} ({db_parts[0] if db_parts else 'none'} ~ {db_parts[-1] if db_parts else ''})"
    )

    t_total = time.time()

    # 2. 一次性 load daily_basic 在 [start, end] 范围内需要的列
    needed_src_cols = ["symbol", PARTITION_COL, *sorted({s for _, s in cols_pairs})]
    if args.dry_run:
        needed_src_cols = [
            "symbol",
            PARTITION_COL,
            "pe_ttm",
            "dv_ratio",
            "dv_ttm",
            "turnover_rate",
        ]

    t = time.time()
    db_chunks = []
    for p in db_parts:
        df = manager.read(
            SOURCE_TABLE, where={PARTITION_COL: p}, columns=needed_src_cols
        )
        if df is not None and not df.empty:
            db_chunks.append(df)
    if not db_chunks:
        print("Error: daily_basic is empty in [start, end]")
        return 1
    db = pd.concat(db_chunks, ignore_index=True)
    print(f"daily_basic loaded: {len(db)} rows in {time.time() - t:.1f}s")
    del db_chunks

    # 3. 一次性 load stock_valuation 在 [start, end] 范围内的所有 partitions
    # NOTE: 必须读全部列 (不能只读 [symbol, date, target_cols]),否则 upsert_write
    # 写回时会把没读的列以 NaN 覆盖,破坏 stock_valuation 表的其他数据.
    t = time.time()
    sv_chunks = []
    for p in sv_parts:
        df = manager.read(TABLE, where={PARTITION_COL: p})
        if df is not None and not df.empty:
            sv_chunks.append(df)
    if not sv_chunks:
        print("Error: stock_valuation is empty in [start, end]")
        return 1
    sv = pd.concat(sv_chunks, ignore_index=True)
    print(f"stock_valuation loaded: {len(sv)} rows in {time.time() - t:.1f}s")
    del sv_chunks

    # 4. fillna from daily_basic
    total_filled = 0
    for tgt, src in cols_pairs:
        if tgt not in sv.columns or src not in db.columns:
            logger.warning("skip %s: not in both tables", tgt)
            continue
        mask = sv[tgt].isna()
        n_nan = int(mask.sum())
        if n_nan == 0:
            logger.info("%s: 0 NaN, skip", tgt)
            continue
        if args.dry_run:
            logger.info("[DRY] %s: %d/%d rows have NaN", tgt, n_nan, len(sv))
            continue
        # merge (symbol, date) -> use db[tgt_col] as filling source
        # 注意：tgt 和 src 列名可能不同，所以需要临时 rename
        if src != tgt:
            db_local = db[["symbol", PARTITION_COL, src]].rename(columns={src: tgt})
        else:
            db_local = db[["symbol", PARTITION_COL, tgt]]
        # 将 db_local 中的 tgt 值填空到 sv.tgt 的 NaN 行
        before = sv[tgt].isna().sum()
        merged = sv.merge(
            db_local, on=["symbol", PARTITION_COL], how="left", suffixes=("", "_src")
        )
        if f"{tgt}_src" in merged.columns:
            # 仅 fillna 之前是 NaN 的行
            fill_mask = merged[tgt].isna() & merged[f"{tgt}_src"].notna()
            merged.loc[fill_mask, tgt] = merged.loc[fill_mask, f"{tgt}_src"]
            n_filled = int(fill_mask.sum())
            merged = merged.drop(columns=[f"{tgt}_src"])
        else:
            n_filled = 0
        sv = merged
        total_filled += n_filled
        after = sv[tgt].isna().sum()
        logger.info("%s: filled %d, before=%d after=%d", tgt, n_filled, before, after)

    if args.dry_run:
        print("\n[DRY-RUN] No data written")
        return 0

    if total_filled == 0:
        print("\nNo fills needed — schema already complete")
        return 0

    # 5. 按 partition 写回
    print(f"\nWriting {total_filled} filled values back to partitions...")
    t = time.time()
    # 保留 PARTITION_COL datetime 类型 (manager 期望)
    sv[PARTITION_COL] = pd.to_datetime(sv[PARTITION_COL])
    n_written = 0
    n_partitions = 0
    for partition, df_part in sv.groupby(PARTITION_COL):
        partition_str = (
            partition.strftime("%Y-%m-%d")
            if hasattr(partition, "strftime")
            else str(partition)
        )
        manager.upsert_write(TABLE, df_part, partition_value=partition_str)
        n_partitions += 1
        if n_partitions % 500 == 0:
            print(
                f"  written {n_partitions}/{len(sv_parts)} partitions ({time.time() - t:.0f}s)"
            )
    print(
        f"\nALL DONE: {n_partitions} partitions updated, {total_filled} fills, {time.time() - t_total:.1f}s total"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
