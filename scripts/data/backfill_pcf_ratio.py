"""回填 stock_valuation.pcf_ratio 列（AKShare 补 Tushare 缺失）。

背景：
  Tushare daily_basic 不提供 pcf_ratio 字段，导致 stock_valuation 表的 pcf_ratio 列全 NaN。
  AKShare 的 stock_value_em 接口提供完整 pcf_ratio（实测 0 NaN）。
  本脚本用 AKShare 单只调用，按列 patch（只覆盖 pcf_ratio / pcf_ratio_ttm 等 AK 独有的列），
  不动 Tushare 已经写好的 dv_ratio / dv_ttm / turnover_ratio 等列。

用法：
  uv run python3 scripts/data/backfill_pcf_ratio.py \\
      --start 2026-06-26 --end 2026-07-09 --workers 5

  --dry-run              仅打印计划，不写入
  --start / --end        指定日期区间（YYYY-MM-DD），仅在已有分区上 patch
  --workers              并发数（默认 5，AKShare 限流建议不超过 8）

退出码：
  0 = 成功
  1 = 参数错 / 无可用分区 / AKShare 不可用
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.core.config import MARKET_DATA_DIR  # noqa: E402
from analysis_v2.core.schemas import TABLES  # noqa: E402
from analysis_v2.core.store.manager import StoreManager  # noqa: E402
from analysis_v2.data.akshare_adapter import AKShareDataSource  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("backfill_pcf")

TABLE = "stock_valuation"
PARTITION_COL = "date"
PK = ["symbol", "date"]
PATCH_COLS = ["pcf_ratio", "peg_ratio"]  # AKShare 独有 + Tushare 缺失列


def list_partitions_in_range(manager: StoreManager, start: str, end: str) -> list[str]:
    """列出 [start, end] 范围内已有的 stock_valuation 分区（仅 patch 已有分区）。"""
    parts = sorted(manager.list_partitions(TABLE))
    return [p for p in parts if start <= p <= end]


def patch_partition(
    manager: StoreManager,
    ak: AKShareDataSource | None,
    partition: str,
    dry_run: bool,
) -> tuple[int, int, int]:
    """对单个分区做 patch：
    1. 读已有 parquet（含 tushare 全列）
    2. 取所有 symbol
    3. 用 AKShare 批量调 get_valuation(list[start=partition, end=partition])
    4. 仅把 pcf_ratio / peg_ratio 列按 (symbol, date) merge 回已有 df
    5. upsert 写回

    dry_run=True 时只读已有 parquet，不调 AKShare，估算 patchable 单元数。

    返回 (rows_total, rows_patchedable, rows_failed)
    """
    existing = manager.read(TABLE, where={PARTITION_COL: partition})
    if existing is None or existing.empty:
        return 0, 0, 0
    rows_total = len(existing)

    pcf_already = int(
        existing.get("pcf_ratio", pd.Series(dtype=float)).notna().sum()
    ) if "pcf_ratio" in existing.columns else 0

    if dry_run:
        patched = rows_total - pcf_already
        logger.info(
            "partition %s: rows=%d, pcf_already=%d, would patch %d cells",
            partition, rows_total, pcf_already, patched,
        )
        return rows_total, patched, 0

    assert ak is not None
    symbols = sorted(existing["symbol"].unique().tolist())
    sym_set = set(symbols)

    # AKShare list 调用，5 并发
    ak_dict = ak.get_valuation(symbols, start_date=partition, end_date=partition)
    if not isinstance(ak_dict, dict):
        logger.warning("partition %s: AKShare returned non-dict, skip", partition)
        return rows_total, 0, 0

    # 合并所有 akshare df 为单 DataFrame，仅保留 patch 列 + join key
    ak_frames = []
    for sym, df in ak_dict.items():
        if df is None or df.empty:
            continue
        if sym not in sym_set:
            continue
        sub = df.reset_index() if df.index.name == "date" else df.copy()
        if "date" not in sub.columns:
            # akshare 单只返回的 df 索引通常是 date
            sub = df.reset_index()
        date_col = next((c for c in sub.columns if "date" in c.lower()), None)
        if date_col is None or date_col != "date":
            if date_col is not None:
                sub = sub.rename(columns={date_col: "date"})
            else:
                continue
        sub["symbol"] = sym
        keep = ["symbol", "date"] + [c for c in PATCH_COLS if c in sub.columns]
        ak_frames.append(sub[keep])

    if not ak_frames:
        return rows_total, 0, 0

    ak_df = pd.concat(ak_frames, ignore_index=True)
    ak_df["date"] = pd.to_datetime(ak_df["date"]).dt.strftime("%Y-%m-%d")
    existing["date"] = pd.to_datetime(existing["date"]).dt.strftime("%Y-%m-%d")

    merged = existing.merge(
        ak_df, on=["symbol", "date"], how="left", suffixes=("", "_ak")
    )

    # 仅在 ak 提供非 NaN 值时覆盖
    patched = 0
    for col in PATCH_COLS:
        ak_col = f"{col}_ak" if f"{col}_ak" in merged.columns else col
        if ak_col not in merged.columns:
            continue
        mask = merged[ak_col].notna()
        if mask.any():
            merged.loc[mask, col] = merged.loc[mask, ak_col]
            patched += int(mask.sum())
        if ak_col != col:
            merged = merged.drop(columns=[ak_col])

    logger.info(
        "partition %s: rows=%d, patched %d cells (was pcf_already=%d)",
        partition, rows_total, patched, pcf_already,
    )

    # 写回：upsert_write 需要 schema 全列，merged 已含全部 schema 列
    merged["date"] = pd.to_datetime(merged["date"])
    manager.upsert_write(TABLE, merged, partition_value=partition)
    return rows_total, patched, 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", required=True, help="起始日期 YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="结束日期 YYYY-MM-DD")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    start, end = args.start, args.end
    if start > end:
        print("Error: --start > --end")
        return 1

    manager = StoreManager(MARKET_DATA_DIR, table_registry=TABLES)
    parts = list_partitions_in_range(manager, start, end)
    if not parts:
        print(f"Error: no existing partitions in [{start}, {end}]")
        return 1
    print(f"Found {len(parts)} partitions to patch: {parts[0]} ~ {parts[-1]}")

    ak = AKShareDataSource()
    if not ak.is_available():
        print("Error: AKShare data source not available")
        return 1

    t0 = time.time()
    total_rows = total_patched = 0
    parts_iter = parts
    for i, p in enumerate(parts_iter, 1):
        r, patched, _ = patch_partition(manager, None if args.dry_run else ak, p, args.dry_run)
        total_rows += r
        total_patched += patched
        dt = time.time() - t0
        rate = i / dt if dt > 0 else 0
        eta = (len(parts) - i) / rate if rate > 0 else 0
        logger.info(
            "  [%d/%d] elapsed=%.0fs, eta=%.0fs",
            i,
            len(parts),
            dt,
            eta,
        )

    elapsed = time.time() - t0
    print(
        f"\nDone in {elapsed:.0f}s. Partitions={len(parts)}, rows={total_rows}, "
        f"cells_patched={total_patched}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
