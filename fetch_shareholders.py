#!/usr/bin/env python3
import akshare as ak
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import time
from pathlib import Path

OUTPUT_DIR = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/quarterly/shareholder")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

symbols_file = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/ml_data/factors/commercial_symbols.txt"

def load_symbols():
    with open(symbols_file, 'r') as f:
        return [line.strip() for line in f if line.strip()][:900]

def fetch_shareholder_data(symbol):
    try:
        stock_code = symbol.replace('.SZ', '').replace('.SH', '').replace('.BJ', '').replace('.BJ', '')
        df = ak.stock_main_stock_holder(stock=stock_code)
        if df is not None and len(df) > 0:
            df = df.copy()
            df['symbol'] = symbol
            return symbol, df, len(df)
    except Exception as e:
        pass
    return symbol, None, 0

def main():
    symbols = load_symbols()
    print(f"Loaded {len(symbols)} symbols")

    results = []
    success_count = 0
    total_rows = 0
    completed = 0

    start_time = time.time()

    with ThreadPoolExecutor(max_workers=20) as executor:
        future_to_symbol = {executor.submit(fetch_shareholder_data, sym): sym for sym in symbols}

        for future in as_completed(future_to_symbol):
            symbol, df, rows = future.result()
            completed += 1

            if df is not None and rows > 0:
                success_count += 1
                total_rows += rows
                results.append(df)

            if completed % 50 == 0:
                elapsed = time.time() - start_time
                print(f"Progress: {completed}/{len(symbols)} | Success: {success_count} | Rows: {total_rows} | Elapsed: {elapsed:.1f}s")

    if results:
        all_data = pd.concat(results, ignore_index=True)
        output_file = OUTPUT_DIR / "shareholder_data.parquet"
        all_data.to_parquet(output_file, index=False)
        print(f"\nSaved {success_count} stocks, {total_rows} rows to {output_file}")
    else:
        print("\nNo data collected!")

    print(f"Final: {success_count} stocks, {total_rows} rows")

if __name__ == "__main__":
    main()