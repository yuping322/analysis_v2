"""Phase 1: Tushare 下载 15 张表（修复: 指数表只用指数代码）"""
import os, time, logging
from datetime import datetime

os.environ["ANALYSIS_DEFAULT_DATA_SOURCE"] = "tushare"
os.environ["ANALYSIS_TRUST_ENV"] = "false"

from analysis_v2.core import config as _cfg
_cfg.DEFAULT_DATA_SOURCE = "tushare"
_cfg.TRUST_ENV = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("phase1")

from analysis_v2.data import _ensure_initialized
_ensure_initialized()
from analysis_v2.data_download.fetcher import DataFetcher
from analysis_v2.core.config import ALL_SYMBOLS_FILE, INDICES

fetcher = DataFetcher()
today = datetime.now().strftime("%Y-%m-%d")
stocks = [s.strip() for s in ALL_SYMBOLS_FILE.read_text().splitlines() if s.strip()]
indices = INDICES  # only 9 indices
logger.info("Stocks: %d, Indices: %d", len(stocks), len(indices))

def fetch(table, syms, start, end, workers=1):
    logger.info(">>> %s [%s~%s] syms=%d", table, start, end, len(syms))
    try:
        fetcher.fetch(symbols=syms, start_date=start, end_date=end, tables=[table], force=True, max_workers=workers)
    except Exception as e:
        logger.error("!!! %s: %s", table, e)

# ── Batch 0: 指数表（只用 INDICES，9 个代码，超快）──
logger.info("=" * 60)
logger.info("Batch 0: Index tables (9 indices only)")
logger.info("=" * 60)
fetch("index_spot", indices, today, today, 1)
time.sleep(2)
fetch("index_weight", indices, "2026-01-01", today, 1)
time.sleep(2)
fetch("index_weekly", indices, "2020-01-01", today, 1)
time.sleep(2)
fetch("index_monthly", indices, "2020-01-01", today, 1)
time.sleep(2)
fetch("block_deal_summary", stocks, "2026-04-01", today, 1)
time.sleep(5)

# ── Batch 1: stock_monthly（逐 symbol，分批降速）──
logger.info("=" * 60)
logger.info("Batch 1: stock_monthly")
logger.info("=" * 60)
B = 100  # reduce batch size to avoid 500/min limit
for i in range(0, len(stocks), B):
    logger.info("--- stock_monthly [%d-%d] ---", i, i+B)
    fetch("stock_monthly", stocks[i:i+B], "2020-01-01", today, 1)
    time.sleep(60)  # 60s gap to respect 500/min limit

# ── Batch 2: 逐 symbol 事件表（交错分批）──
logger.info("=" * 60)
logger.info("Batch 2: Per-symbol tables")
logger.info("=" * 60)
per_sym = ["disclosure_date", "share_structure", "management_holdings", "revenue_composition"]
for i in range(0, len(stocks), B):
    batch = stocks[i:i+B]
    logger.info("=== Event batch [%d-%d] ===", i, i+len(batch))
    for t in per_sym:
        fetch(t, batch, "2024-01-01", today, 1)
        time.sleep(5)
    time.sleep(60)

# ── Batch 3: ETF/Fund/ConvertBond 历史 ──
logger.info("=" * 60)
logger.info("Batch 3: ETF/Fund histories")
logger.info("=" * 60)
fund_tables = ["etf_hist", "fund_nav", "fund_portfolio", "convert_bond_hist"]
for i in range(0, len(stocks), B):
    batch = stocks[i:i+B]
    logger.info("=== Fund batch [%d-%d] ===", i, i+len(batch))
    for t in fund_tables:
        fetch(t, batch, "2024-01-01", today, 1)
        time.sleep(5)
    time.sleep(60)

# ── Batch 4: call_auction ──
logger.info("=" * 60)
logger.info("Batch 4: call_auction")
logger.info("=" * 60)
for i in range(0, len(stocks), 50):
    fetch("call_auction", stocks[i:i+50], "2026-04-01", today, 1)
    time.sleep(60)

logger.info("=== PHASE 1 ALL DONE ===")
