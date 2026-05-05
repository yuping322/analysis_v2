"""Download 1 year of full data for all symbols from factors CSV"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys
import os
import time

PROJECT = "/Users/fengzhi/Downloads/git2/analysis_v2"
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)

from analysis_v2.data_fetch.fetcher import DataFetcher

# Load symbols
with open(os.path.join(PROJECT, "benchmark_results/factors_symbols.txt")) as f:
    symbols = [line.strip() for line in f if line.strip()]

print(f"Loading data for {len(symbols)} stocks, 1 year backfill...")
start = time.time()

fetcher = DataFetcher()
fetcher.backfill(symbols=symbols, years=1, force=False)

elapsed = time.time() - start
print(f"\n=== Complete in {elapsed:.1f}s ===")
