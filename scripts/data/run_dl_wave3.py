"""
Wave 3: Event表第二批, top_shareholders, institution_holdings,
        meta表, shareholder_changes
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys, os, time, logging

PROJECT = "/Users/fengzhi/Downloads/git2/analysis_v2"
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("wave3")

with open("all_symbols.txt") as f:
    symbols = [line.strip() for line in f if line.strip()]
logger.info(f"Loaded {len(symbols)} symbols")

from analysis_v2.data_fetch.fetcher import DataFetcher
fetcher = DataFetcher()

total_start = time.time()

# Group 1: Event表第二批
logger.info("--- Group 1: performance_forecast + performance_express + institutional_research + goodwill ---")
start = time.time()
fetcher.backfill(symbols=symbols, years=5, tables=[
    "performance_forecast", "performance_express",
    "institutional_research", "goodwill"
], force=False)
logger.info(f"Group 1 done in {time.time()-start:.1f}s")

# Group 2: top_shareholders + institution_holdings
logger.info("--- Group 2: top_shareholders + institution_holdings ---")
start = time.time()
fetcher.backfill(symbols=symbols, years=5, tables=["top_shareholders", "institution_holdings"], force=False)
logger.info(f"Group 2 done in {time.time()-start:.1f}s")

# Group 3: Meta表
logger.info("--- Group 3: concept_member + name_history + st_history ---")
start = time.time()
fetcher.backfill(symbols=symbols, years=5, tables=["concept_member", "name_history", "st_history"], force=False)
logger.info(f"Group 3 done in {time.time()-start:.1f}s")

# Group 4: shareholder_changes
logger.info("--- Group 4: shareholder_changes ---")
start = time.time()
fetcher.backfill(symbols=symbols, years=5, tables=["shareholder_changes"], force=False)
logger.info(f"Group 4 done in {time.time()-start:.1f}s")

total = time.time() - total_start
logger.info(f"Wave 3 TOTAL: {total:.1f}s")
