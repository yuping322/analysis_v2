"""
stock_daily 10年回填 — 单表下载
使用 DataFetcher backfill 方法，只下载 stock_daily 表
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys, os, time, logging

PROJECT = "/Users/fengzhi/Downloads/git2/analysis_v2"
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_stock_daily")

with open("all_symbols.txt") as f:
    symbols = [line.strip() for line in f if line.strip()]
logger.info(f"Loaded {len(symbols)} symbols")

from analysis_v2.data_fetch.fetcher import DataFetcher
fetcher = DataFetcher()

start = time.time()
logger.info("Starting stock_daily 10yr backfill...")
fetcher.backfill(symbols=symbols, years=10, tables=["stock_daily"], force=False)
elapsed = time.time() - start
logger.info(f"=== DONE in {elapsed:.1f}s ===")
