"""补 2026-07-20/21 stock_daily 行情。

背景：
- 2026-07-20 stock_daily 原 data_0.parquet 只有 289 行 qfq
- 2026-07-21 完全没数据
- upsert_write 之前把 schema 不一致的数据 (date 字典 vs date32) 合并写入了同一文件，
  留下 corrupt 的 data.parquet。pq.read_table 走 ParquetDataset 报 schema merge error
  但 pq.ParquetFile.read() 可以直接读 row group 把 289 行救出来。

策略：
1. 对每个目标日期：
   a. 看目录下是否有 parquet 文件
   b. 如果读出来行数 < 期望 16500 (5500 symbols x 3 adjusts)，就当 corrupt 处理
   c. 删 corrupt 文件（289 行只是 16500 的真子集，无信息损失）
   d. 调 _fetch_stock_daily(force=True) 拉 3 个 adjust 重写
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(ROOT))

import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.data_download.fetcher import FetchContext, DataFetcher
from analysis_v2.data_download.config import DEFAULT_BASE_DIR
from analysis_v2.core.schemas import get_table_schema
from analysis_v2.core.store.manager import StoreManager

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("fix_stock_daily")


def _is_corrupt_or_incomplete(table_dir: Path, expected_min_rows: int = 15000) -> tuple[bool, int]:
    """检查目录下 parquet 是否 corrupt 或行数过少。返回 (needs_replace, current_rows)。"""
    if not table_dir.exists():
        return True, 0
    files = sorted(table_dir.glob("*.parquet"))
    if not files:
        return True, 0
    total_rows = 0
    for f in files:
        try:
            t = pq.read_table(str(f))
            total_rows += t.num_rows
        except Exception as exc:
            log.warning("  file %s is corrupt: %s", f.name, exc)
            return True, total_rows
    if total_rows < expected_min_rows:
        log.warning("  total rows %d < %d, will replace", total_rows, expected_min_rows)
        return True, total_rows
    return False, total_rows


def fix_one_date(date: str, symbols: list[str]) -> dict:
    from datetime import datetime
    mgr = StoreManager(base_dir=DEFAULT_BASE_DIR)
    schema = get_table_schema("stock_daily")
    table_dir = mgr._partition.raw_partition_path(
        "stock_daily",
        storage_layer=schema.storage_layer,
        partition_by="date",
        partition_value=date,
    )
    if table_dir is None:
        raise RuntimeError(f"cannot resolve table_dir for {date}")

    needs, current = _is_corrupt_or_incomplete(table_dir)
    if needs:
        # 删 corrupt / 不完整文件（数据只是 16500 的真子集，无信息损失）
        if table_dir.exists():
            for f in table_dir.glob("*.parquet"):
                log.warning("[%s] removing %s (was %d rows)", date, f.name, current)
                f.unlink()

    # 重新拉（3 adjusts 一次性都拉）
    end_dt = datetime.strptime(date, "%Y-%m-%d")
    ctx = FetchContext(
        symbols=symbols,
        start_date=end_dt,
        end_date=end_dt,
        force=True,
    )
    fetcher = DataFetcher()
    n = fetcher._fetch_stock_daily(ctx)
    log.info("[%s] handler wrote %d rows", date, n)

    # 验证
    df = mgr.read("stock_daily", where={"date": date})
    out = {"date": date, "rows": int(df.shape[0]), "cols": int(df.shape[1])}
    if "adjust" in df.columns:
        out["adjust_counts"] = df["adjust"].value_counts().to_dict()
    nulls = df.isna().sum()
    out["null_cols"] = {k: int(v) for k, v in nulls.items() if v > 0}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", nargs="+", required=True, help="YYYY-MM-DD ...")
    ap.add_argument("--pool", default="SMALL", help="stock pool name")
    args = ap.parse_args()

    from analysis_v2.core.symbols import get_stock_pool
    symbols = get_stock_pool(args.pool, date=args.dates[-1])
    log.info("Using pool=%s: %d symbols", args.pool, len(symbols))

    overall_t = time.time()
    for d in args.dates:
        log.info("=== Fixing %s ===", d)
        t0 = time.time()
        try:
            r = fix_one_date(d, symbols)
            log.info("[%s] done in %.1fs: %s", d, time.time() - t0, r)
        except Exception as exc:
            log.error("[%s] failed: %s", d, exc)
            import traceback
            log.error(traceback.format_exc())
            raise
    log.info("=== All dates done in %.1fs ===", time.time() - overall_t)


if __name__ == "__main__":
    main()
