"""Backfill missing factor categories for 2023 (parallel).

直接调 pipeline.run()，分 2 段 6 个月并发跑（避免同时加载市场数据冲突）。
"""
from __future__ import annotations

import gc
import logging
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime, timedelta

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("backfill_2023_parallel")

# 8 个 category（去掉 alpha = 0 因子）
MISSING_CATEGORIES = [
    "buy_pressure",
    "defense_sector",
    "defense_sentiment",
    "industry",
    "macro",
    "momentum",
    "sentiment",
    "strategy_a",
    "strategy_a_novel",
]

# 2 段 6 个月
WINDOWS = [
    ("2023-01-01", "2023-06-30"),
    ("2023-07-01", "2023-12-31"),
]

OUTPUT_DIR = "data_cache/factors"


def _run_segment(args):
    """Worker function for multiprocessing.Pool."""
    ws, we, categories, output_dir = args
    from analysis_v2.data.abstract_data_source import DataSourceContext
    from analysis_v2.data.session_cache import SessionDataSource
    from analysis_v2.data.storage import StorageDataSource
    from analysis_v2.factor_batch.pipeline import run
    from analysis_v2.factor_batch.types import BatchConfig

    lookback_days = 250
    lb_start = (
        datetime.strptime(ws, "%Y-%m-%d") - timedelta(days=lookback_days * 2)
    ).strftime("%Y-%m-%d")

    base_ds = StorageDataSource()
    total_days = (
        datetime.strptime(we, "%Y-%m-%d") - datetime.strptime(lb_start, "%Y-%m-%d")
    ).days

    from analysis_v2.core.config import ALL_SYMBOLS_FILE
    with open(ALL_SYMBOLS_FILE) as f:
        symbols = [line.strip() for line in f if line.strip() and not line.startswith("#")]

    session_ds = SessionDataSource(
        base_ds,
        symbols=symbols,
        end_date=we,
        max_daily_count=total_days + 100,
        lookback_start=lb_start,
    )
    DataSourceContext.set_data_source(session_ds)

    config = BatchConfig(
        symbols=symbols,
        start_date=ws,
        end_date=we,
        categories=categories,
        output_dir=output_dir,
        adjust="none",
        force=False,
        chunk_days=60,
        lookback_days=lookback_days,
        workers=4,
    )

    t0 = time.time()
    try:
        result = run(config)
        elapsed = time.time() - t0
        return {
            "window": f"{ws} ~ {we}",
            "status": result.status,
            "dates_total": result.dates_total,
            "dates_processed": result.dates_processed,
            "dates_failed": result.dates_failed,
            "rows_written": result.rows_written,
            "factors_written_cols": len(result.written_factor_cols),
            "errors": len(result.errors),
            "elapsed_s": round(elapsed, 1),
        }
    finally:
        session_ds.close()
        DataSourceContext.set_data_source(None)
        gc.collect()


def main():
    tasks = [(ws, we, MISSING_CATEGORIES, OUTPUT_DIR) for ws, we in WINDOWS]
    total_t0 = time.time()
    with mp.Pool(processes=2) as pool:
        results = pool.map(_run_segment, tasks)
    total_elapsed = time.time() - total_t0
    logger.info("━━━ ALL DONE in %.1fs ━━━", total_elapsed)
    for r in results:
        logger.info("  %s", r)


if __name__ == "__main__":
    main()
