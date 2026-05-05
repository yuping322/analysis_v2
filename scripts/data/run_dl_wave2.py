"""
Wave 2: margin_trading, limit_data, block_trade, dragon_tiger_detail,
        ah_premium, money_flow 扩展, event 表第一批
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys, os, time, logging

PROJECT = "/Users/fengzhi/Downloads/git2/analysis_v2"
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("wave2")

with open("all_symbols.txt") as f:
    symbols = [line.strip() for line in f if line.strip()]
logger.info(f"Loaded {len(symbols)} symbols")

from analysis_v2.data_fetch.fetcher import DataFetcher
fetcher = DataFetcher()

total_start = time.time()

# Group 1: margin_trading + limit_data
logger.info("--- Group 1: margin_trading + limit_data (5yr) ---")
start = time.time()
fetcher.backfill(symbols=symbols, years=5, tables=["margin_trading", "limit_data"], force=False)
logger.info(f"Group 1 done in {time.time()-start:.1f}s")

# Group 2: block_trade + dragon_tiger_detail + ah_premium
logger.info("--- Group 2: block_trade + dragon_tiger_detail + ah_premium (5yr) ---")
start = time.time()
fetcher.backfill(symbols=symbols, years=5, tables=["block_trade", "dragon_tiger_detail", "ah_premium"], force=False)
logger.info(f"Group 2 done in {time.time()-start:.1f}s")

# Group 3: money_flow 扩展 (5yr)
logger.info("--- Group 3: money_flow 扩展 (5yr) ---")
start = time.time()
fetcher.backfill(symbols=symbols, years=5, tables=["money_flow"], force=False)
logger.info(f"Group 3 done in {time.time()-start:.1f}s")

# Group 4: Event 表第一批
logger.info("--- Group 4: equity_pledge + restricted_release + repurchase (5yr) ---")
start = time.time()
fetcher.backfill(symbols=symbols, years=5, tables=["equity_pledge", "restricted_release", "repurchase"], force=False)
logger.info(f"Group 4 done in {time.time()-start:.1f}s")

total = time.time() - total_start
logger.info(f"Wave 2 TOTAL: {total:.1f}s")
