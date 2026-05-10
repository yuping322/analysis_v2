"""第三次重试 - 极小 batch + 大延迟，避免触发 tushare DNS 封锁"""
from datetime import datetime, timedelta
import time
from analysis_v2.core import config
config.DEFAULT_DATA_SOURCE = "tushare"

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("download_retry3")

from analysis_v2.data import _ensure_initialized, DataSourceContext
_ensure_initialized()
from analysis_v2.data_download.fetcher import DataFetcher
from analysis_v2.core.config import ALL_SYMBOLS_FILE

fetcher = DataFetcher()
today = datetime.now().strftime("%Y-%m-%d")
symbols = [s.strip() for s in ALL_SYMBOLS_FILE.read_text().splitlines() if s.strip()] if ALL_SYMBOLS_FILE.exists() else ["000001.SZ"]

def fetch_small(table, syms, start, end, workers=1):
    logger.info(">>> %s (%d symbols)", table, len(syms))
    try:
        fetcher.fetch(symbols=syms, start_date=start, end_date=end, tables=[table], force=True, max_workers=workers)
    except Exception as e:
        logger.error("!!! %s: %s", table, e)
    time.sleep(5)  # 5s delay between tables

# Tiny batches to avoid DNS blocking
s50 = symbols[:50]
s100 = symbols[:100]

# Per-symbol tables with per-symbol delay
for i in range(0, len(symbols), 50):
    batch = symbols[i:i+50]
    logger.info(">>> Symbol batch %d-%d", i, i+50)
    for t in ("index_weekly", "index_monthly"):
        fetch_small(t, batch, "2023-01-01", today, 1)
    for t in ("index_weight", "index_spot"):
        fetch_small(t, batch, "2026-01-01", today, 1)
    fetch_small("stock_monthly", batch, "2020-01-01", today, 1)
    time.sleep(10)

logger.info("=== ALL DONE ===")
