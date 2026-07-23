"""Backfill missing factor categories for 2023.

2023 年多个日期缺 9 个 category（vs 2024 同期）:
alpha, buy_pressure, defense_sector, defense_sentiment,
industry, macro, momentum, sentiment, strategy_a, strategy_a_novel

补完后 dim_scores 2023 的 10 个全 0 维度应该自动解锁。
"""
from __future__ import annotations

import gc
import logging
import sys
import time
from datetime import datetime, timedelta

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("backfill_2023")

# 2024 同期 vs 2023 缺的 category
# alpha category 在 registry 中为 0 因子（pipeline fallback 到 raw），
# 所以跳过它。剩下 9 个 category 是 dim_scores 解锁的关键。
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

# 分 4 段：每段 3 个月；窗口内部再由 pipeline 按小块处理。
WINDOWS = [
    ("2023-01-01", "2023-03-31"),
    ("2023-04-01", "2023-06-30"),
    ("2023-07-01", "2023-09-30"),
    ("2023-10-01", "2023-12-31"),
]

OUTPUT_DIR = "data_cache/factors"


def run_one_window(ws: str, we: str) -> dict:
    """调 pipeline.run() 跑一个窗口。"""
    from analysis_v2.data.abstract_data_source import DataSourceContext
    from analysis_v2.data.session_cache import SessionDataSource
    from analysis_v2.data.storage import StorageDataSource
    from analysis_v2.factor_batch.pipeline import run
    from analysis_v2.factor_batch.types import BatchConfig

    # 2023 年全市场行情体量较大。小回溯窗口和单 worker 避免一次性
    # 建立多个全市场 panel，代价是每个窗口会多做一些边界预热计算。
    lookback_days = 120
    lb_start = (
        datetime.strptime(ws, "%Y-%m-%d") - timedelta(days=lookback_days * 2)
    ).strftime("%Y-%m-%d")

    base_ds = StorageDataSource()
    total_days = (datetime.strptime(we, "%Y-%m-%d") - datetime.strptime(lb_start, "%Y-%m-%d")).days

    # 从 all_symbols.txt 加载全市场股票池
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
        categories=MISSING_CATEGORIES,
        output_dir=OUTPUT_DIR,
        adjust="none",
        force=False,
        chunk_days=10,
        lookback_days=lookback_days,
        workers=1,
    )

    t0 = time.time()
    result = run(config)
    elapsed = time.time() - t0

    session_ds.close()
    DataSourceContext.set_data_source(None)
    gc.collect()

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


def main():
    summaries = []
    total_t0 = time.time()
    for ws, we in WINDOWS:
        logger.info("━━━ Window %s ~ %s ━━━", ws, we)
        try:
            summary = run_one_window(ws, we)
            logger.info("Result: %s", summary)
            summaries.append(summary)
        except Exception as e:
            logger.exception("Window %s ~ %s failed", ws, we)
            summaries.append({"window": f"{ws} ~ {we}", "error": str(e)})

    total_elapsed = time.time() - total_t0
    logger.info("━━━ ALL DONE in %.1fs ━━━", total_elapsed)
    for s in summaries:
        logger.info("  %s", s)


if __name__ == "__main__":
    main()
