"""
Wave 1: 核心数据下载 — 并行处理 financial_balance, financial_cashflow, stock_daily 10年回填
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys, os, time, logging

PROJECT = "/Users/fengzhi/Downloads/git2/analysis_v2"
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("wave1")

# 加载全量股票
with open("all_symbols.txt") as f:
    symbols = [line.strip() for line in f if line.strip()]
logger.info(f"Loaded {len(symbols)} symbols")

from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.config import INDEX_VALUATION_CODES

fetcher = DataFetcher()

# =========================================================
# Part A: stock_daily + financial_balance + financial_cashflow
# 不传 --force，已有分区自动跳过
# =========================================================
logger.info("=" * 60)
logger.info("Part A: 10年回填 — stock_daily, financial_balance, financial_cashflow")
logger.info("=" * 60)

tables_a = ["stock_daily", "financial_balance", "financial_cashflow"]
start_a = time.time()
fetcher.backfill(symbols=symbols, years=10, tables=tables_a, force=False)
elapsed_a = time.time() - start_a
logger.info(f"Part A done in {elapsed_a:.1f}s")

# =========================================================
# Part B: index_valuation 强制刷新（已有旧数据2005~2022，需要覆盖）
# =========================================================
logger.info("=" * 60)
logger.info("Part B: 强制刷新 index_valuation")
logger.info("=" * 60)

start_b = time.time()
fetcher.backfill(symbols=INDEX_VALUATION_CODES, years=10, tables=["index_valuation"], force=True)
elapsed_b = time.time() - start_b
logger.info(f"Part B done in {elapsed_b:.1f}s")

total = time.time() - start_a
logger.info(f"Wave 1 TOTAL: {total:.1f}s")
