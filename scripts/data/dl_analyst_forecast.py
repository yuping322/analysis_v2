#!/usr/bin/env python3
"""
补充 analyst_forecast 数据到 900 只股票
"""
import sys, time, logging, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT = "/Users/fengzhi/Downloads/git2/analysis_v2"
sys.path.insert(0, PROJECT)
os.chdir(PROJECT)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

import pandas as pd
from analysis_v2.data.router import AutoDataSource
from analysis_v2.data_fetch.fetcher import DataFetcher, FetchContext
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema

ds = AutoDataSource(cache_ttl=30)
ds.invalidate_cache()

fetcher = DataFetcher()
normalizer = DataNormalizer()

repo_root = Path(PROJECT)
all_symbols = (repo_root / "data_cache/ml_data/factors/commercial_symbols.txt").read_text().strip().splitlines()
print(f"Loaded {len(all_symbols)} symbols")

base = repo_root / "data_cache" / "market_data" / "quarterly" / "analyst_forecast"
existing_symbols = set()
for f in base.rglob("*.parquet"):
    df = pd.read_parquet(f)
    existing_symbols.update(df["symbol"].unique())
print(f"Existing analyst_forecast symbols: {len(existing_symbols)}")

target_total = 900
missing_symbols = [s for s in all_symbols if s not in existing_symbols]
symbols_to_fetch = missing_symbols[: target_total - len(existing_symbols)]
print(f"Need to fetch: {len(symbols_to_fetch)} symbols (target: {target_total})")

t0 = time.time()
schema = get_table_schema("analyst_forecast")
rows = []
done = 0

def fetch_analyst_forecast(sym):
    try:
        r = ds.get_analyst_forecast(sym)
        if r is not None and not r.empty:
            return normalizer.normalize("analyst_forecast", r, {"symbol": sym})
    except Exception as e:
        pass
    return None

print(f"Fetching analyst_forecast for {len(symbols_to_fetch)} symbols...")
with ThreadPoolExecutor(max_workers=8) as pool:
    futures = {pool.submit(fetch_analyst_forecast, sym): sym for sym in symbols_to_fetch}
    for f in as_completed(futures):
        result = f.result()
        if result is not None and not result.empty:
            rows.append(result)
        done += 1
        if done % 100 == 0:
            print(f"  Progress: {done}/{len(symbols_to_fetch)}")

if rows:
    combined = pd.concat(rows, ignore_index=True)
    combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
    fetcher._upsert_write("analyst_forecast", combined)
    print(f"analyst_forecast: ADDED {len(combined)} rows for {combined['symbol'].nunique()} symbols, {time.time()-t0:.0f}s")
else:
    print(f"analyst_forecast: NO DATA")

final_symbols = set()
for f in base.rglob("*.parquet"):
    df = pd.read_parquet(f)
    final_symbols.update(df["symbol"].unique())
print(f"Final analyst_forecast symbols: {len(final_symbols)}")
print(f"Total time: {time.time()-t0:.0f}s")