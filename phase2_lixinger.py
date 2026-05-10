"""Phase 2: Lixinger(理杏仁) 下载 12 张宏观/股东表"""
import os, time, logging
from datetime import datetime

os.environ["ANALYSIS_DEFAULT_DATA_SOURCE"] = "lixinger"

from analysis_v2.core import config as _cfg
_cfg.DEFAULT_DATA_SOURCE = "lixinger"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("phase2")

from analysis_v2.data import _ensure_initialized
_ensure_initialized()
from analysis_v2.data_download.fetcher import DataFetcher
from analysis_v2.core.config import ALL_SYMBOLS_FILE

fetcher = DataFetcher()
today = datetime.now().strftime("%Y-%m-%d")
symbols = [s.strip() for s in ALL_SYMBOLS_FILE.read_text().splitlines() if s.strip()]
logger.info("Symbols: %d, source=lixinger", len(symbols))

def fetch(table, syms, start, end, workers=1):
    logger.info(">>> %s [%s~%s]", table, start, end)
    try:
        fetcher.fetch(symbols=syms, start_date=start, end_date=end, tables=[table], force=True, max_workers=workers)
    except Exception as e:
        logger.error("!!! %s: %s", table, e)

# ── Batch 1: Macro tables (single-call, fast) ──
logger.info("=" * 60)
logger.info("Batch 1: Macro tables")
logger.info("=" * 60)
macro_tables = [
    "cpi_data", "ppi_data", "pmi_index", "gdp_data",
    "m2_supply", "foreign_trade", "social_financing",
    "gold_price", "crude_oil", "currency_exchange_rate",
    "macro_series",
]
for t in macro_tables:
    fetch(t, symbols, "2018-01-01", today, 1)

# ── Batch 2: top10_float_shareholders (per-symbol but small per symbol) ──
logger.info("=" * 60)
logger.info("Batch 2: top10_float_shareholders")
logger.info("=" * 60)
fetch("top10_float_shareholders", symbols[:500], "2024-01-01", today, 2)
time.sleep(5)
fetch("top10_float_shareholders", symbols[500:], "2024-01-01", today, 2)

# ── Batch 3: Tables also in tushare Phase 1 (backup in case tushare fails) ──
logger.info("=" * 60)
logger.info("Batch 3: Backup tables (if tushare Phase 1 missed)")
logger.info("=" * 60)
for t in ("block_deal_summary", "etf_hist", "fund_nav", "fund_portfolio"):
    fetch(t, symbols, "2024-01-01", today, 2)

logger.info("=== PHASE 2 ALL DONE ===")
