"""回填 stock_valuation.pcf_ratio / peg_ratio 列（v2，单 symbol + 大并发）。

相比 backfill_pcf_ratio.py 的差异：
  - 不调 AKShare batch 接口（避免 as_completed timeout=300 限制）
  - 单 symbol 顺序 + ThreadPoolExecutor(workers=20) 高并发
  - 进度可见，失败重试 3 次
  - 支持 --symbols 限定（默认全量），便于测试

用法:
    uv run python3 scripts/data/backfill_pcf_v2.py --dry-run \\
        --start 2026-07-20 --end 2026-07-21 --max-symbols 100

    uv run python3 scripts/data/backfill_pcf_v2.py \\
        --start 2026-07-04 --end 2026-07-21 --workers 20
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
logger = logging.getLogger("backfill_pcf_v2")

TABLE = "stock_valuation"
PARTITION_COL = "date"
PK = ["symbol", "date"]
PATCH_COLS = ["pcf_ratio", "peg_ratio"]


def fetch_one_with_retry(
    ak: AKShareDataSource, symbol: str, date: str, max_retries: int = 3
) -> pd.DataFrame:
    """单 symbol + date 调 AKShare，失败重试。"""
    last_err = None
    for attempt in range(max_retries):
        try:
            return ak.get_valuation(symbol, start_date=date, end_date=date)
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (attempt + 1))
    logger.debug("fetch_one_with_retry failed for %s %s: %s", symbol, date, last_err)
    return pd.DataFrame()


def patch_partition(
    manager: StoreManager,
    ak: AKShareDataSource,
    partition: str,
    symbols: list[str],
    workers: int,
    dry_run: bool,
) -> tuple[int, int, int]:
    """对单个分区做 patch。

    Returns: (rows_total, pcf_patched, peg_patched)
    """
    existing = manager.read(TABLE, where={PARTITION_COL: partition})
    if existing is None or existing.empty:
        return 0, 0, 0
    rows_total = len(existing)

    if dry_run:
        pcf_nan = int(existing.get("pcf_ratio", pd.Series(dtype=float)).isna().sum())
        peg_nan = int(existing.get("peg_ratio", pd.Series(dtype=float)).isna().sum())
        logger.info(
            "partition %s: rows=%d, pcf_nan=%d, peg_nan=%d",
            partition, rows_total, pcf_nan, peg_nan,
        )
        return rows_total, 0, 0

    sym_set = set(symbols)

    # 并发 fetch
    results: dict[str, pd.DataFrame] = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {
            ex.submit(fetch_one_with_retry, ak, s, partition): s for s in symbols
        }
        for n, fut in enumerate(as_completed(futures), 1):
            sym = futures[fut]
            df = fut.result()
            if df is not None and not df.empty:
                results[sym] = df
            if n % 200 == 0:
                rate = n / (time.time() - t0)
                logger.info(
                    "  %s: %d/%d symbols fetched, rate=%.1f/s",
                    partition, n, len(symbols), rate,
                )

    # 合并 ak 数据
    ak_frames = []
    for sym, df in results.items():
        if sym not in sym_set or df is None or df.empty:
            continue
        sub = df.reset_index() if df.index.name == "date" else df.copy()
        if "date" not in sub.columns:
            sub = df.reset_index()
        date_col = next((c for c in sub.columns if "date" in c.lower()), None)
        if date_col is None:
            continue
        if date_col != "date":
            sub = sub.rename(columns={date_col: "date"})
        sub["symbol"] = sym
        keep = ["symbol", "date"] + [c for c in PATCH_COLS if c in sub.columns]
        ak_frames.append(sub[keep])

    if not ak_frames:
        logger.info("partition %s: no AK data fetched", partition)
        return rows_total, 0, 0

    ak_df = pd.concat(ak_frames, ignore_index=True)
    ak_df["date"] = pd.to_datetime(ak_df["date"]).dt.strftime("%Y-%m-%d")
    existing["date"] = pd.to_datetime(existing["date"]).dt.strftime("%Y-%m-%d")

    merged = existing.merge(
        ak_df, on=["symbol", "date"], how="left", suffixes=("", "_ak")
    )

    pcf_patched = peg_patched = 0
    for col in PATCH_COLS:
        ak_col = f"{col}_ak" if f"{col}_ak" in merged.columns else col
        if ak_col not in merged.columns:
            continue
        mask = merged[ak_col].notna()
        if mask.any():
            merged.loc[mask, col] = merged.loc[mask, ak_col]
            n = int(mask.sum())
            if col == "pcf_ratio":
                pcf_patched = n
            else:
                peg_patched = n
        if ak_col != col:
            merged = merged.drop(columns=[ak_col])

    merged["date"] = pd.to_datetime(merged["date"])
    manager.upsert_write(TABLE, merged, partition_value=partition)
    logger.info(
        "partition %s: rows=%d, pcf_patched=%d, peg_patched=%d (%.0fs)",
        partition, rows_total, pcf_patched, peg_patched, time.time() - t0,
    )
    return rows_total, pcf_patched, peg_patched


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", required=True, help="起始日期 YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="结束日期 YYYY-MM-DD")
    parser.add_argument("--workers", type=int, default=20, help="AKShare 并发数")
    parser.add_argument(
        "--max-symbols", type=int, default=None, help="限定 symbol 数（测试用）"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    start, end = args.start, args.end
    if start > end:
        print("Error: --start > --end")
        return 1

    manager = StoreManager(MARKET_DATA_DIR, table_registry=TABLES)
    parts = sorted(
        p for p in manager.list_partitions(TABLE)
        if start <= p <= end
    )
    if not parts:
        print(f"Error: no partitions in [{start}, {end}]")
        return 1
    print(f"Found {len(parts)} partitions: {parts[0]} ~ {parts[-1]}")

    # 从第一个分区取 symbol 列表
    first_df = manager.read(TABLE, where={PARTITION_COL: parts[-1]})
    if first_df is None or first_df.empty:
        print(f"Error: partition {parts[-1]} empty")
        return 1
    symbols = sorted(first_df["symbol"].unique().tolist())
    if args.max_symbols:
        symbols = symbols[: args.max_symbols]
        print(f"  (limited to {len(symbols)} symbols)")
    print(f"Symbols: {len(symbols)}")

    ak = AKShareDataSource()
    if not ak.is_available():
        print("Error: AKShare not available")
        return 1

    t0 = time.time()
    total_rows = total_pcf = total_peg = 0
    for i, p in enumerate(parts, 1):
        r, pcf, peg = patch_partition(
            manager, ak, p, symbols, args.workers, args.dry_run
        )
        total_rows += r
        total_pcf += pcf
        total_peg += peg
        elapsed = time.time() - t0
        rate = i / elapsed if elapsed > 0 else 0
        eta = (len(parts) - i) / rate if rate > 0 else 0
        logger.info(
            "  [%d/%d] elapsed=%.0fs eta=%.0fs",
            i, len(parts), elapsed, eta,
        )

    elapsed = time.time() - t0
    print(
        f"\nDone in {elapsed:.0f}s. Partitions={len(parts)}, rows={total_rows}, "
        f"pcf_patched={total_pcf}, peg_patched={total_peg}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
