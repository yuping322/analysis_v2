"""第二阶段：补充缺失数据（修复 auto-handler 后）"""
import os
import sys
import logging
from datetime import datetime

os.environ["ANALYSIS_DEFAULT_DATA_SOURCE"] = "tushare"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("download_phase2")

from analysis_v2.data import _ensure_initialized
_ensure_initialized()

from analysis_v2.data_download.fetcher import DataFetcher
from analysis_v2.core.config import ALL_SYMBOLS_FILE

def fetch_table(fetcher, table, symbols, start, end, workers=4):
    logger.info("--- %s [%s ~ %s] ---", table, start, end)
    try:
        fetcher.fetch(
            symbols=symbols,
            start_date=start,
            end_date=end,
            tables=[table],
            force=True,
            max_workers=workers,
        )
        return True
    except Exception as e:
        logger.error("%s failed: %s", table, e)
        return False

def main():
    fetcher = DataFetcher()
    today = datetime.now().strftime("%Y-%m-%d")

    if ALL_SYMBOLS_FILE.exists():
        symbols = [s.strip() for s in ALL_SYMBOLS_FILE.read_text().splitlines() if s.strip()]
    else:
        symbols = ["000001.SZ", "000002.SZ", "600000.SH"]

    logger.info("Symbols: %d", len(symbols))

    # ── 2A: Per-symbol quarterly (top10_float_shareholders) ──
    logger.info("=" * 60)
    logger.info("Phase 2A: top10_float_shareholders (per-symbol, now iterates correctly)")
    logger.info("=" * 60)
    fetch_table(fetcher, "top10_float_shareholders", symbols, "2024-01-01", today, workers=4)

    # ── 2B: Per-symbol event tables ──
    logger.info("=" * 60)
    logger.info("Phase 2B: Performance forecast/express (per-symbol, fixed)")
    logger.info("=" * 60)
    for table in ("performance_forecast", "performance_express"):
        fetch_table(fetcher, table, symbols, "2024-01-01", today, workers=4)

    # ── 2C: ETF / Fund per-symbol tables ──
    logger.info("=" * 60)
    logger.info("Phase 2C: ETF/Fund/ConvertBond per-symbol")
    logger.info("=" * 60)
    for table in ("etf_hist", "fund_nav", "convert_bond_hist"):
        fetch_table(fetcher, table, symbols, "2024-01-01", today, workers=4)

    # ── 2D: Fund portfolio (uses fund_code not symbol, different handling) ──
    logger.info("=" * 60)
    logger.info("Phase 2D: Fund portfolio")
    logger.info("=" * 60)
    fetch_table(fetcher, "fund_portfolio", symbols, "2024-01-01", today, workers=1)

    logger.info("=" * 60)
    logger.info("ALL DONE!")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
