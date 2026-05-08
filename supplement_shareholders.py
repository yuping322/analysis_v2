"""补充 institution_holdings 和 top_shareholders 数据到 900 只股票

目标：
1. institution_holdings 当前只有630只股票，需要补充到900只
2. top_shareholders 当前只有40只股票，需要补充到900只
3. 时间范围：2023-01-01 到 2026-05-08
"""

import sys
import time
import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent))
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

repo_root = Path(__file__).resolve().parent
symbols_file = repo_root / "data_cache/ml_data/factors/commercial_symbols.txt"
all_symbols = symbols_file.read_text().strip().splitlines()[:900]
print(f"Loaded {len(all_symbols)} symbols from commercial_symbols.txt")

def normalize_symbol(s):
    """Normalize symbol to numeric code (without exchange suffix)."""
    return s.split('.')[0] if '.' in s else s

def get_existing_symbols(table_name, start_date="2023-01-01", end_date="2026-05-08"):
    """Get set of symbols that already have data in the given date range."""
    from analysis_v2.core.store import StoreManager
    from analysis_v2.core.config import CACHE_DIR
    
    store = StoreManager(base_dir=CACHE_DIR)
    where = {"report_date": (start_date, end_date)}
    try:
        df = store.read(table_name, where=where)
        if df is not None and not df.empty:
            if "symbol" in df.columns:
                return set(df["symbol"].unique())
    except Exception as e:
        logging.warning(f"Failed to read {table_name} from store: {e}")
    return set()

def fetch_parallel_for_missing(table_name, symbols, max_workers=8):
    """Fetch data for missing symbols in parallel."""
    schema = get_table_schema(table_name)
    if schema is None:
        print(f"  {table_name}: schema not found, skipping")
        return 0
        
    fetch_fn = None
    context_key = "symbol"
    
    if table_name == "institution_holdings":
        fetch_fn = lambda s, sd, ed: ds.get_institution_holdings(s, start_date=sd, end_date=ed)
    elif table_name == "top_shareholders":
        fetch_fn = lambda s, sd, ed: ds.get_top_shareholders(s, start_date=sd, end_date=ed)
    else:
        print(f"  {table_name}: unsupported table")
        return 0
    
    rows = []
    done = 0
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fetch_fn, sym, "2023-01-01", "2026-05-08"): sym for sym in symbols}
        for f in as_completed(futures):
            result = f.result()
            if result is not None and not result.empty:
                rows.append(result)
            done += 1
            if done % 100 == 0:
                elapsed = time.time() - start_time
                print(f"  {table_name}: {done}/{len(symbols)} ({elapsed:.0f}s)")
    
    if rows:
        combined = pd.concat(rows, ignore_index=True)
        combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
        fetcher._upsert_write(table_name, combined)
        elapsed = time.time() - start_time
        print(f"  {table_name}: DONE - {len(combined)} rows, {time.time()-t0:.0f}s, {elapsed:.0f}s total")
        return len(combined)
    else:
        print(f"  {table_name}: NO DATA")
        return 0

# Get existing symbols for each table
existing_ih = get_existing_symbols("institution_holdings")
existing_ts = get_existing_symbols("top_shareholders")

# Normalize for comparison
existing_ts_normalized = set([normalize_symbol(s) for s in existing_ts])

# Find missing symbols
missing_ih = [s for s in all_symbols if s not in existing_ih]
missing_ts = [normalize_symbol(s) for s in all_symbols if normalize_symbol(s) not in existing_ts_normalized]

print(f"\nExisting institution_holdings: {len(existing_ih)} symbols")
print(f"Missing institution_holdings: {len(missing_ih)} symbols")
print(f"\nExisting top_shareholders: {len(existing_ts_normalized)} symbols")
print(f"Missing top_shareholders: {len(missing_ts)} symbols")

t0 = time.time()

# ---- institution_holdings ----
if missing_ih:
    print(f"\n--- Fetching institution_holdings for {len(missing_ih)} missing symbols ---")
    fetch_parallel_for_missing("institution_holdings", missing_ih)
else:
    print("\n--- institution_holdings: No missing symbols ---")

# ---- top_shareholders ----
if missing_ts:
    print(f"\n--- Fetching top_shareholders for {len(missing_ts)} missing symbols ---")
    fetch_parallel_for_missing("top_shareholders", missing_ts)
else:
    print("\n--- top_shareholders: No missing symbols ---")

print(f"\n=== ALL DONE in {time.time()-t0:.0f}s ===")