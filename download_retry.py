"""重试因 DNS 超时/API 问题而失败的表"""
from datetime import datetime
from analysis_v2.core import config
config.DEFAULT_DATA_SOURCE = "tushare"

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("download_retry")

from analysis_v2.data import _ensure_initialized, DataSourceContext
_ensure_initialized()
from analysis_v2.data_download.fetcher import DataFetcher
from analysis_v2.core.config import ALL_SYMBOLS_FILE

def fetch(table, symbols, start, end, workers=2):
    logger.info(">>> %s", table)
    try:
        fetcher.fetch(symbols=symbols, start_date=start, end_date=end, tables=[table], force=True, max_workers=workers)
    except Exception as e:
        logger.error("!!! %s: %s", table, e)

fetcher = DataFetcher()
today = datetime.now().strftime("%Y-%m-%d")
symbols = [s.strip() for s in ALL_SYMBOLS_FILE.read_text().splitlines() if s.strip()] if ALL_SYMBOLS_FILE.exists() else ["000001.SZ"]
syms500 = symbols[:500]
syms200 = symbols[:200]
syms100 = symbols[:100]

# Retry 1: Stock/index weekly/monthly (DNS issue during prev run)
for t in ("stock_monthly", "index_weekly", "index_monthly"):
    fetch(t, syms500, "2020-01-01", today, 2)

# Retry 2: index_weight, index_spot, index_minute
fetch("index_weight", syms100, "2026-01-01", today, 1)
fetch("index_spot", symbols, today, today, 1)
fetch("block_deal_summary", symbols, "2026-04-01", today, 1)

# Retry 3: call_auction
fetch("call_auction", syms200, "2026-04-01", today, 1)

# Retry 4: Event tables
for t in ("disclosure_date", "management_holdings", "revenue_composition", "share_structure"):
    fetch(t, syms500, "2024-01-01", today, 2)

# Retry 5: ETF/Fund/ConvertBond per-symbol (reduce workers for rate limit)
for t in ("etf_hist", "fund_nav", "convert_bond_hist", "fund_portfolio"):
    fetch(t, syms200, "2024-01-01", today, 1)

# Retry 6: top10_float_shareholders
fetch("top10_float_shareholders", syms500, "2024-01-01", today, 2)

logger.info("=== ALL DONE ===")
