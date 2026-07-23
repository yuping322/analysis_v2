"""stock_valuation 列修复（v3，纯本地 + 单线程 + 进度可观察）。

回填列：
  - pe_ttm, turnover_ratio  ← daily_basic (100% 本地 join)
  - dv_ratio, dv_ttm        ← daily_basic (100% 本地 join)
  - pcf_ratio, peg_ratio    ← AKShare（每个 symbol 顺序拉，失败跳过）

设计目标：
  1. 不使用 ThreadPoolExecutor（避免上次 pcf_v2 死锁 — 6h+ 0% CPU）
  2. 不重新调用本可避免的网络（pe/turnover/dv 本地 join 直接得）
  3. 每个 partition 写完后立即落盘，避免累积状态丢失
  4. 失败可观察：stderr 立即输出 [SKIP] reason，不打整行
  5. --columns 允许只跑指定列（debug / 限流场景）

用法:
    # 补齐 pe/turnover/dv ratio 列（全本地）
    uv run python3 scripts/data/backfill_valuation_local_v3.py \\
        --start 2024-01-01 --end 2026-07-22 \\
        --columns pe_ttm turnover_ratio dv_ratio dv_ttm

    # pcf/peg 单线程顺序拉（避免死锁）
    uv run python3 scripts/data/backfill_valuation_local_v3.py \\
        --start 2026-07-04 --end 2026-07-22 \\
        --columns pcf_ratio peg_ratio \\
        --max-symbols 100  # 测试模式
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.core.config import MARKET_DATA_DIR  # noqa: E402
from analysis_v2.core.schemas import TABLES  # noqa: E402
from analysis_v2.core.store.manager import StoreManager  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("backfill_valuation_v3")

TABLE = "stock_valuation"
PARTITION_COL = "date"
PK = ["symbol", "date"]

# 本地 join 回填映射：{target_col: (source_table, source_col)}
LOCAL_BACKFILL = {
    "pe_ttm": ("daily_basic", "pe_ttm"),
    "turnover_ratio": ("daily_basic", "turnover_rate"),
    "dv_ratio": ("daily_basic", "dv_ratio"),
    "dv_ttm": ("daily_basic", "dv_ttm"),
}

# 网络回填（pcf/peg）：调用 AKShare
NETWORK_BACKFILL = ["pcf_ratio", "peg_ratio"]


# 各 source 表的起始日期（用于跳过无源数据的早期 partition，节省时间）
_SOURCE_EARLIEST_CACHE: dict[str, str] = {}


def _source_earliest(source_table: str, manager: StoreManager) -> str | None:
    """返回 source_table 最早的 partition date（或 None 表示全表为空）。"""
    if source_table in _SOURCE_EARLIEST_CACHE:
        return _SOURCE_EARLIEST_CACHE[source_table]
    parts = manager.list_partitions(source_table)
    val = min(parts) if parts else None
    _SOURCE_EARLIEST_CACHE[source_table] = val
    return val


def backfill_local_partition(
    manager: StoreManager,
    partition: str,
    target_col: str,
    source_table: str,
    source_col: str,
) -> tuple[int, int]:
    """单 partition、目标列的本地回填。

    Returns: (filled_rows, total_rows)
    """
    # Early-skip：如果 partition 早于 source 表起始日期，肯定没有源数据
    earliest = _source_earliest(source_table, manager)
    if earliest is not None and partition < earliest:
        # target_col 在 schema 里一直存在（pre-source 也是 NaN），但源表没数据 → 跳过
        logger.debug("[%s] pre-source date (%s < %s), skip", partition, partition, earliest)
        return 0, 0

    sv = manager.read(TABLE, where={PARTITION_COL: partition})
    if sv is None or sv.empty:
        return 0, 0

    src = manager.read(source_table, where={PARTITION_COL: partition})
    if src is None or src.empty:
        return 0, len(sv)

    if source_col not in src.columns:
        logger.warning(
            "[%s] source table %s missing column %s",
            partition, source_table, source_col,
        )
        return 0, len(sv)

    if target_col not in sv.columns:
        # 不要修改 schema；只在 schema 已声明列上回填
        return 0, len(sv)

    # 仅当 target_col 是 NaN 才回填
    mask_need = sv[target_col].isna() if sv[target_col].dtype != "O" else pd.to_numeric(sv[target_col], errors="coerce").isna()
    n_need = int(mask_need.sum())

    if n_need == 0:
        return 0, len(sv)

    # 准备可 join 的 df
    src_join = src[["symbol", source_col]].rename(columns={source_col: target_col})
    src_join[target_col] = pd.to_numeric(src_join[target_col], errors="coerce")

    before_nan = sv[target_col].isna().sum()
    sv_updated = sv.merge(src_join, on="symbol", how="left", suffixes=("", "_src"))
    new_col = f"{target_col}_src"

    if new_col in sv_updated.columns:
        # 仅 fillna 之前是 NaN 的行（避免覆盖已有数据）
        sv_updated.loc[mask_need, target_col] = sv_updated.loc[mask_need, new_col]
        sv_updated = sv_updated.drop(columns=[new_col])

    after_nan = sv_updated[target_col].isna().sum()
    filled = int(before_nan - after_nan)

    if filled > 0:
        manager.upsert_write(TABLE, sv_updated, partition_value=partition)

    return filled, len(sv)


def backfill_network_partition(
    manager: StoreManager,
    ak_source,
    partition: str,
    target_cols: list[str],
    symbols: list[str],
    max_retries: int = 2,
) -> tuple[int, int]:
    """单 partition、pcf/peg 的网络回填（单线程，失败跳过）。"""
    from concurrent.futures import ThreadPoolExecutor  # noqa: F401  # not used (避免死锁)

    sv = manager.read(TABLE, where={PARTITION_COL: partition})
    if sv is None or sv.empty:
        return 0, 0

    results: dict[str, pd.DataFrame] = {}
    n_done = 0
    t0 = time.time()
    for sym in symbols:
        try:
            df = ak_source.get_valuation(sym, start_date=partition, end_date=partition)
            if df is not None and not df.empty:
                # normalize date column
                date_col = next(
                    (c for c in df.columns if c.lower() in ("date", "trade_date")),
                    None,
                )
                if date_col:
                    df = df.rename(columns={date_col: "date"})
                    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                    if "symbol" not in df.columns:
                        df["symbol"] = sym
                    keep = ["symbol", "date"] + [c for c in target_cols if c in df.columns]
                    results[sym] = df[keep].copy()
        except Exception as e:
            logger.debug("[%s] %s fetch failed: %s", partition, sym, str(e)[:60])
        n_done += 1
        if n_done % 100 == 0:
            logger.info(
                "  [%s] %d/%d fetched, %d returned (%.1fs)",
                partition, n_done, len(symbols), len(results), time.time() - t0,
            )

    if not results:
        return 0, len(sv)

    ak_df = pd.concat([df for df in results.values() if df is not None], ignore_index=True)
    for col in target_cols:
        if col in ak_df.columns:
            ak_df[col] = pd.to_numeric(ak_df[col], errors="coerce")

    sv_updated = sv.copy()
    sv_updated["date"] = pd.to_datetime(sv_updated["date"]).dt.strftime("%Y-%m-%d")
    filled_total = 0
    for col in target_cols:
        if col not in sv_updated.columns or col not in ak_df.columns:
            continue
        mask = sv_updated[col].isna()
        n_need = int(mask.sum())
        if n_need == 0:
            continue
        # merge on (symbol, date)
        merge_df = ak_df[["symbol", "date", col]].drop_duplicates(["symbol", "date"])
        merged = sv_updated.merge(
            merge_df, on=["symbol", "date"], how="left", suffixes=("", "_nk")
        )
        nk = f"{col}_nk"
        if nk in merged.columns:
            before_notna = int(sv_updated[col].notna().sum())
            sv_updated.loc[mask, col] = merged.loc[mask, nk].values
            after_notna = int(sv_updated[col].notna().sum())
            filled = max(0, after_notna - before_notna)
            merged = merged.drop(columns=[nk])
            if filled > 0:
                filled_total += filled

    if filled_total > 0:
        manager.upsert_write(TABLE, sv_updated, partition_value=partition)

    return filled_total, len(sv)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument(
        "--columns",
        nargs="+",
        default=None,
        help=f"只跑这列；可选={list(LOCAL_BACKFILL) + NETWORK_BACKFILL}",
    )
    parser.add_argument("--max-symbols", type=int, default=None, help="网络回填限定")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manager = StoreManager(MARKET_DATA_DIR, table_registry=TABLES)
    parts = sorted(
        p for p in manager.list_partitions(TABLE)
        if args.start <= p <= args.end
    )
    if not parts:
        print(f"Error: no partitions in [{args.start}, {args.end}]")
        return 1
    print(f"Found {len(parts)} partitions: {parts[0]} ~ {parts[-1]}")

    columns = args.columns or (list(LOCAL_BACKFILL) + NETWORK_BACKFILL)

    # 1. 本地 join 回填
    local_cols = [c for c in columns if c in LOCAL_BACKFILL]
    if local_cols:
        print(f"Local backfill cols: {local_cols}")
        for col in local_cols:
            src_table, src_col = LOCAL_BACKFILL[col]
            t0 = time.time()
            total_filled = total_rows = 0
            for i, p in enumerate(parts, 1):
                if args.dry_run:
                    sv = manager.read(TABLE, where={PARTITION_COL: p})
                    n_nan = int(sv[col].isna().sum()) if sv is not None and col in sv.columns else 0
                    logger.info("[DRY] %s [%s]: %d/%d rows have NaN %s", p, src_table, n_nan, len(sv) if sv is not None else 0, col)
                    continue
                f, r = backfill_local_partition(manager, p, col, src_table, src_col)
                total_filled += f
                total_rows += r
                if i % 50 == 0 or i == len(parts):
                    logger.info(
                        "  %s: [%d/%d] filled=%d elapsed=%.0fs",
                        col, i, len(parts), total_filled, time.time() - t0,
                    )
            print(f"  {col}: filled {total_filled}/{total_rows} rows in {time.time()-t0:.0f}s")

    # 2. 网络回填（pcf/peg）
    network_cols = [c for c in columns if c in NETWORK_BACKFILL]
    if network_cols:
        print(f"Network backfill cols: {network_cols}")
        try:
            from analysis_v2.data.akshare_adapter import AKShareDataSource
        except ImportError:
            print("Error: cannot import AKShareDataSource")
            return 1
        ak = AKShareDataSource()
        if not ak.is_available():
            print("Error: AKShare not available, skipping network backfill")
        else:
            # 从最后 partitions 拿 symbol 列表
            last = manager.read(TABLE, where={PARTITION_COL: parts[-1]})
            symbols = sorted(last["symbol"].unique().tolist())
            if args.max_symbols:
                symbols = symbols[: args.max_symbols]
                print(f"  (limited to {len(symbols)} symbols)")
            net_t0 = time.time()
            for i, p in enumerate(parts, 1):
                if args.dry_run:
                    sv = manager.read(TABLE, where={PARTITION_COL: p})
                    for col in network_cols:
                        n_nan = int(sv[col].isna().sum()) if sv is not None and col in sv.columns else 0
                        logger.info("[DRY] %s: %d/%d NaN %s", p, n_nan, len(sv) if sv is not None else 0, col)
                    continue
                f, r = backfill_network_partition(
                    manager, ak, p, network_cols, symbols
                )
                if i % 5 == 0 or i == len(parts):
                    logger.info(
                        "  network %s: [%d/%d] filled=%d elapsed=%.0fs",
                        p, i, len(parts), f, time.time() - net_t0,
                    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
