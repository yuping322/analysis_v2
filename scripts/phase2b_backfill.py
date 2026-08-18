#!/usr/bin/env python3
"""Phase 2b: 2017-2023 因子回填 — 在 tmux 中持久化运行。

用法:
    python3 scripts/phase2b_backfill.py [--year 2017] [--window-months 6]
"""

import argparse
import gc
import logging
import os
import sys
import time

import pandas as pd

# ── 项目路径 ──
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.dirname(_HERE)
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

# ── 坏因子清单（broadcast shape error）──
BAD_FACTORS = {"DELTA_ROE", "DELTA_ROA1", "DELTA_ROA2", "F_SCORE"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase2b")


def _resolve_pool_symbols(pool_name: str, date: str) -> list[str]:
    """从命名池解析股票列表。"""
    from analysis_v2.core.symbols import get_stock_pool

    return get_stock_pool(pool_name, date=date)


def run_backfill(
    start_date: str, end_date: str, window_months: int = 6, workers: int = 2
):
    """对指定日期范围运行 factor_batch 回填。"""
    from analysis_v2.factor_batch.pipeline import run as pipeline_run
    from analysis_v2.factor_batch.types import BatchConfig

    # 解析股票池
    symbols = _resolve_pool_symbols("AA", end_date)
    logger.info("Pool AA resolved: %d symbols", len(symbols))

    # 分解成多窗
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    total_months = (end.year - start.year) * 12 + (end.month - start.month)

    if window_months and total_months > window_months:
        windows = []
        cur = start
        while cur < end:
            wn = cur + pd.DateOffset(months=window_months) - pd.Timedelta(days=1)
            wn = min(wn, end)
            windows.append((cur.strftime("%Y-%m-%d"), wn.strftime("%Y-%m-%d")))
            cur = wn + pd.Timedelta(days=1)
    else:
        windows = [(start_date, end_date)]

    logger.info(
        "Phase 2b: %s ~ %s → %d windows (~%d months each), skip_factors=%s",
        start_date,
        end_date,
        len(windows),
        window_months or total_months,
        sorted(BAD_FACTORS),
    )

    for i, (ws, we) in enumerate(windows):
        logger.info("═══ Window %d/%d: %s ~ %s ═══", i + 1, len(windows), ws, we)

        config = BatchConfig(
            symbols=symbols,
            start_date=ws,
            end_date=we,
            chunk_days=50,
            lookback_days=120,
            workers=workers,
            skip_factors=BAD_FACTORS,
        )

        t0 = time.time()
        result = pipeline_run(config)
        elapsed = time.time() - t0
        logger.info(
            "Window %d done: status=%s, dates=%d/%d, factors=%d, elapsed=%.1fs",
            i + 1,
            result.status,
            result.dates_processed,
            result.dates_total,
            result.factors_total,
            elapsed,
        )

        if result.failed_factor_names:
            logger.warning(
                "Window %d failed factors: %s",
                i + 1,
                sorted(result.failed_factor_names),
            )
        if result.errors:
            logger.warning("Window %d errors (%d):", i + 1, len(result.errors))
            for err in result.errors[:5]:
                logger.warning("  - %s", err)

        gc.collect()

    logger.info("═══ Phase 2b ALL DONE ═══")
    logger.info("Range: %s ~ %s, Windows: %d", start_date, end_date, len(windows))


def main():
    parser = argparse.ArgumentParser(description="Phase 2b: 2017-2023 因子回填")
    parser.add_argument(
        "--year", type=str, default=None, help="单年（如 2017），不指定则全量 2017-2023"
    )
    parser.add_argument(
        "--window-months", type=int, default=6, help="每窗月数（默认 6）"
    )
    parser.add_argument("--workers", type=int, default=2, help="并行度（默认 2）")
    args = parser.parse_args()

    if args.year:
        start = f"{args.year}-01-01"
        end = f"{args.year}-12-31"
    else:
        start = "2017-01-01"
        end = "2023-12-31"

    run_backfill(start, end, window_months=args.window_months, workers=args.workers)


if __name__ == "__main__":
    main()
