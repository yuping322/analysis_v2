"""Temporary script to backfill stock_info with all symbols."""
import sys, logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

from pathlib import Path
from datetime import datetime
import pandas as pd

from analysis_v2.data_fetch.fetcher import DataFetcher, FetchContext
from analysis_v2.core.config import PROJECT_ROOT

symbols_file = PROJECT_ROOT / "all_symbols.txt"
symbols = [line.strip() for line in symbols_file.read_text().strip().splitlines() if line.strip()]
print(f"Loaded {len(symbols)} symbols")

fetcher = DataFetcher()
end_dt = datetime.now()
ctx = FetchContext(symbols=symbols, start_date=None, end_date=end_dt, force=True)
fetcher._fetch_stock_info(ctx)

# Verify
from analysis_v2.core.store import StoreManager
from analysis_v2.data_fetch.schemas import TABLES
mgr = StoreManager(str(PROJECT_ROOT / "data_cache" / "market_data"), table_registry=TABLES)
result = mgr.read("stock_info")
if result is not None and not result.empty:
    print(f"\nStored {len(result)} rows")
    print(f"Columns: {list(result.columns)}")
    print(f"Unique symbols: {result['symbol'].nunique()}")
    null_symbols = result['symbol'].isna().sum()
    print(f"Null symbols: {null_symbols}")
    if null_symbols == 0:
        print("SUCCESS: All rows have valid symbol")
    else:
        print(f"WARNING: {null_symbols} rows have null symbol")
    print(result.head())
else:
    print("No data stored")
