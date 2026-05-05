"""
stock_daily 10年回填 — 分批并行版
将5512只股票分批（每批500只），每批内使用DataFetcher的fetch方法
避免batch list导致的大量SSL错误和顺序处理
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
    all_symbols = [line.strip() for line in f if line.strip()]
logger.info(f"Loaded {len(all_symbols)} symbols")

from analysis_v2.data_fetch.fetcher import DataFetcher
fetcher = DataFetcher()

BATCH_SIZE = 300
TOTAL = len(all_symbols)
start = time.time()

for batch_idx in range(0, TOTAL, BATCH_SIZE):
    batch = all_symbols[batch_idx:batch_idx + BATCH_SIZE]
    logger.info(f"Batch {batch_idx//BATCH_SIZE + 1}/{(TOTAL+BATCH_SIZE-1)//BATCH_SIZE}: {len(batch)} symbols ({batch[0]}...{batch[-1]})")
    batch_start = time.time()
    fetcher.fetch(symbols=batch, start_date="2016-01-01", end_date="2026-05-04", tables=["stock_daily"], force=False)
    elapsed = time.time() - batch_start
    logger.info(f"  Batch done in {elapsed:.1f}s")

total_elapsed = time.time() - start
logger.info(f"=== ALL DONE in {total_elapsed:.1f}s ===")
