"""逐日计算 2020年1月 — 只跑 batch 因子 + 宏观快因子。"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime

from analysis_v2.core.config import ALL_SYMBOLS_FILE
from analysis_v2.core.logging_config import setup_logging
from analysis_v2.data import _ensure_initialized, get_trading_calendar
from analysis_v2.factor_batch.pipeline import run
from analysis_v2.factor_batch.types import BatchConfig

logger = logging.getLogger("run_jan2020_fast")


def _load_symbols() -> list[str]:
    if os.path.exists(ALL_SYMBOLS_FILE):
        with open(ALL_SYMBOLS_FILE) as f:
            return [line.strip() for line in f if line.strip()]
    return ["000001.SZ", "002415.SZ", "002594.SZ"]


def main() -> None:
    start_ts = time.time()
    log_name = f"jan2020_fast_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    setup_logging(log_dir="logs/factor_batch", single_file=log_name, level="INFO")
    logger.info("=== 2020年1月 快速因子计算 (batch + macro) ===")

    symbols = _load_symbols()
    logger.info("Loaded %d symbols", len(symbols))

    _ensure_initialized()
    cal = get_trading_calendar(start_date="2020-01-01", end_date="2020-01-31")
    dates = sorted({str(d.date()) for d in cal})
    logger.info("Trading days: %s", dates)

    for i, date in enumerate(dates, 1):
        t0 = time.time()
        logger.info("=" * 60)
        logger.info("[%d/%d] Computing %s ...", i, len(dates), date)

        # 只跑 batch 因子 (technical/momentum/volatility) + 宏观因子 (market 组中的快因子)
        config = BatchConfig(
            start_date=date,
            end_date=date,
            symbols=symbols,
            categories=[
                "technical",
                "momentum",
                "volatility",
                "return_derived",
                "talib",
                "macro",
            ],
        )

        try:
            result = run(config)
            elapsed = time.time() - t0
            logger.info(
                "[%d/%d] %s done: status=%s, batch=%d, individual=%d, "
                "dates=%d/%d, rows=%d, errors=%d, %.1fs",
                i,
                len(dates),
                date,
                result.status,
                result.factors_batch,
                result.factors_individual,
                result.dates_processed,
                result.dates_total,
                result.rows_written,
                len(result.errors),
                elapsed,
            )
        except Exception as e:
            logger.exception("[%d/%d] %s FAILED: %s", i, len(dates), date, e)

    total = time.time() - start_ts
    logger.info("=" * 60)
    logger.info("All done! Total time: %.1fs (%.1f min)", total, total / 60)


if __name__ == "__main__":
    main()
