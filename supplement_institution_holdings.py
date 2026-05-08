#!/usr/bin/env python3
"""补充 institution_holdings 缺失的63只股票数据

使用 EastMoney adapter 获取数据，手动映射列名，并发下载并写入存储。
"""

import sys
import time
import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

import pandas as pd

from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.schemas import get_table_schema, TABLES

# Constants
START_DATE = "2023-01-01"
END_DATE = "2026-05-08"
MAX_WORKERS = 8

# Load missing symbols
with open("missing_ih_symbols.txt") as f:
    missing_symbols = [line.strip() for line in f.readlines() if line.strip()]

print(f"Total missing symbols: {len(missing_symbols)}")
print(f"First 10: {missing_symbols[:10]}")

ds = EastMoneyDataSource()
fetcher = DataFetcher()
schema = get_table_schema("institution_holdings")

# Track results
success_symbols = []
failed_symbols = {}
empty_symbols = []
all_rows = []

def fetch_symbol(symbol: str) -> tuple:
    """Fetch institution holdings for a single symbol."""
    try:
        raw = ds.get_institution_holdings(symbol, start_date=START_DATE, end_date=END_DATE)
        if raw is None or raw.empty:
            return symbol, "empty", None
        
        # Manual column mapping to match schema
        raw = raw.reset_index().copy()
        raw["symbol"] = symbol
        raw["report_date"] = raw["date"]
        raw["institution_code"] = "TOTAL"
        raw["institution_name"] = "机构汇总"
        raw["holding_shares"] = raw["hold_shares"]
        raw["holding_ratio"] = raw["hold_ratio"]
        raw["change"] = pd.NA
        
        # Select only schema columns
        result = raw[["symbol", "report_date", "institution_code", "institution_name", 
                      "holding_shares", "holding_ratio", "change"]].copy()
        
        # Convert numeric types
        result.loc[:, "holding_shares"] = pd.to_numeric(result["holding_shares"], errors="coerce").astype("float64")
        result.loc[:, "holding_ratio"] = pd.to_numeric(result["holding_ratio"], errors="coerce").astype("float64")
        result.loc[:, "change"] = pd.to_numeric(result["change"], errors="coerce").astype("float64")
        
        return symbol, "success", result
    except Exception as e:
        return symbol, "error", str(e)

# Concurrent download
print(f"\nStarting concurrent download with {MAX_WORKERS} workers...")
start_time = time.time()

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = {executor.submit(fetch_symbol, sym): sym for sym in missing_symbols}
    
    for i, future in enumerate(as_completed(futures)):
        symbol, status, data = future.result()
        
        if status == "success":
            success_symbols.append(symbol)
            all_rows.append(data)
        elif status == "empty":
            empty_symbols.append(symbol)
        else:
            failed_symbols[symbol] = data
        
        if (i + 1) % 10 == 0 or (i + 1) == len(missing_symbols):
            elapsed = time.time() - start_time
            print(f"  Progress: {i+1}/{len(missing_symbols)} ({elapsed:.0f}s) - "
                  f"Success: {len(success_symbols)}, Empty: {len(empty_symbols)}, Failed: {len(failed_symbols)}")

# Combine all data
if all_rows:
    combined = pd.concat(all_rows, ignore_index=True)
    # Ensure report_date is datetime format for proper parquet conversion
    combined['report_date'] = pd.to_datetime(combined['report_date']).dt.date
    
    print(f"\nTotal rows fetched: {len(combined)}")
    print(f"Unique symbols: {combined['symbol'].nunique()}")
    dates = combined['report_date'].dropna().tolist()
    if dates:
        sorted_dates = sorted(dates, key=lambda x: pd.Timestamp(x))
        print(f"Date range: {sorted_dates[0]} to {sorted_dates[-1]}")
    
    # Use DataFetcher._upsert_write to properly write data
    print("\nWriting data to storage...")
    fetcher._upsert_write("institution_holdings", combined)
    print(f"Data written successfully!")
else:
    print("\nNo data fetched.")

# Summary
print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"Total missing symbols: {len(missing_symbols)}")
print(f"Successfully fetched: {len(success_symbols)}")
print(f"Empty data (no holdings): {len(empty_symbols)}")
print(f"Failed: {len(failed_symbols)}")
print(f"Total rows added: {len(combined) if all_rows else 0}")

if empty_symbols:
    print(f"\nEmpty symbols ({len(empty_symbols)}):")
    for s in empty_symbols:
        print(f"  {s}")

if failed_symbols:
    print(f"\nFailed symbols ({len(failed_symbols)}):")
    for s, err in failed_symbols.items():
        print(f"  {s}: {err}")

print(f"\nElapsed time: {time.time()-start_time:.0f}s")
