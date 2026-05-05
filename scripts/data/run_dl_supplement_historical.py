"""
补充历史数据 — 全市场5512只股票 10年日线+估值回填
顺序分批通过 DataFetcher.fetch() 下载（AKShare 非线程安全）
已存在数据 upsert 合并更新
小盘股排序优先：创业板/中小板 < SZ主板 < SH主板
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys, os, time, logging

PROJECT = "/Users/fengzhi/Downloads/git2/analysis_v2"
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_supplement")

with open("all_symbols.txt") as f:
    all_symbols = [line.strip() for line in f if line.strip()]
# Filter out BJ exchange stocks (920xxx) - not supported by data sources
all_symbols = [s for s in all_symbols if not s.startswith("920")]
logger.info(f"Loaded {len(all_symbols)} symbols (filtered out BJ 920xxx)")

def _smallcap_key(s):
    code, exch = s.split(".")[0], s.split(".")[1]
    if exch == "SZ":
        if code.startswith(("300","301")): return (0, code)
        if code.startswith(("002","003")): return (1, code)
        if code.startswith(("000","001")): return (2, code)
        return (3, code)
    return (4, code) if exch == "SH" and code.startswith("688") else (5, code)

all_symbols.sort(key=_smallcap_key)
logger.info("Top 20 (smallest cap first): %s", all_symbols[:20])

# Remove mootdx from stock_daily priority (not installed, wastes time)
import analysis_v2.data.router as router
router._METHOD_PRIORITY["get_stock_daily"] = [
    s for s in router._METHOD_PRIORITY["get_stock_daily"] if s != "mootdx"
]

from analysis_v2.data_fetch.fetcher import DataFetcher

fetcher = DataFetcher()

BATCH_SIZE = 300
TOTAL = len(all_symbols)
TABLES = ["stock_daily", "stock_valuation"]
START, END = "2016-01-01", "2026-05-04"
total_batches = (TOTAL + BATCH_SIZE - 1) // BATCH_SIZE
start_time = time.time()

for table_name in TABLES:
    logger.info("=== Downloading %s for %d symbols ===", table_name, TOTAL)
    for batch_idx in range(0, TOTAL, BATCH_SIZE):
        batch = all_symbols[batch_idx:batch_idx + BATCH_SIZE]
        batch_num = batch_idx // BATCH_SIZE + 1
        logger.info("[%d/%d] %s Batch %d symbols (%s..%s)", batch_num, total_batches, table_name, len(batch), batch[0], batch[-1])
        t0 = time.time()
        fetcher.fetch(symbols=batch, start_date=START, end_date=END, tables=[table_name], force=False)
        elapsed = time.time() - t0
        done_total = min(batch_idx + BATCH_SIZE, TOTAL)
        rate = len(batch) / elapsed if elapsed > 0 else 0
        logger.info("  %s batch done in %.1fs (%.1f sym/s) [%d/%d]", table_name, elapsed, rate, done_total, TOTAL)

total = time.time() - start_time
logger.info("=== ALL DONE in %.1fs (%.1f min) ===", total, total / 60)
