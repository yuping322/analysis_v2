"""第三阶段：补充剩余可能的缺失数据"""
import os
import logging
from datetime import datetime

os.environ["ANALYSIS_DEFAULT_DATA_SOURCE"] = "tushare"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("download_phase3")

from analysis_v2.data import _ensure_initialized
_ensure_initialized()

from analysis_v2.data_download.fetcher import DataFetcher
from analysis_v2.core.config import ALL_SYMBOLS_FILE

def fetch_table(fetcher, table, symbols, start, end, workers=1):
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

    # ── 3A: limit_up_pool / limit_down_pool (by-date, fast) ──
    logger.info("=" * 60)
    logger.info("Phase 3A: Limit up/down pool")
    logger.info("=" * 60)
    for table in ("limit_up_pool", "limit_down_pool"):
        fetch_table(fetcher, table, symbols, "2026-01-01", today, workers=1)

    # ── 3B: call_auction (per-symbol, 1 worker to avoid rate limit) ──
    logger.info("=" * 60)
    logger.info("Phase 3B: Call auction")
    logger.info("=" * 60)
    fetch_table(fetcher, "call_auction", symbols[:200], "2026-04-01", today, workers=1)

    # ── 3C: name_history (per-symbol, registered handler) ──
    logger.info("=" * 60)
    logger.info("Phase 3C: Name history")
    logger.info("=" * 60)
    fetch_table(fetcher, "name_history", symbols, "2024-01-01", today, workers=2)

    # ── 3D: ETF/Fund lists (single call, no symbol) ──
    logger.info("=" * 60)
    logger.info("Phase 3D: ETF/Fund lists")
    logger.info("=" * 60)
    for table in ("etf_list", "lof_list", "convert_bond_list"):
        fetch_table(fetcher, table, symbols, today, today, workers=1)

    # ── 3E: ETF/Fund per-symbol (slow, 1 worker for rate limit) ──
    logger.info("=" * 60)
    logger.info("Phase 3E: ETF/Fund per-symbol")
    logger.info("=" * 60)
    for table in ("etf_hist", "convert_bond_hist", "fund_nav"):
        fetch_table(fetcher, table, symbols[:200], "2024-01-01", today, workers=1)

    logger.info("=" * 60)
    logger.info("ALL DONE!")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
