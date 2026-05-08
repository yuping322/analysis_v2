"""补充 top_shareholders 数据到 900 只股票

直接使用 eastmoney API 获取数据，避免并发问题
"""

import sys
import time
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

import pandas as pd
import requests

def normalize_symbol(s):
    return s.split('.')[0] if '.' in s else s

def fetch_top_shareholders_eastmoney(symbol, start_date="2023-01-01", end_date="2026-05-08"):
    """Direct eastmoney API call for top_shareholders."""
    try:
        params = {
            "sortColumns": "HOLDER_RANK",
            "sortTypes": "1",
            "pageSize": 500,
            "pageNumber": 1,
            "reportName": "RPT_F10_EH_HOLDERS",
            "columns": "SECURITY_CODE,END_DATE,HOLDER_NAME,HOLD_NUM,HOLD_NUM_RATIO,HOLDER_MARKET_CAP,SHARES_TYPE,HOLDER_RANK,HOLD_NUM_CHANGE",
            "source": "WEB",
            "client": "WEB",
            "filter": f'(SECURITY_CODE="{symbol}")',
        }
        r = requests.get(
            "https://datacenter-web.eastmoney.com/api/data/v1/get",
            params=params,
            timeout=30,
        )
        data = r.json()
        if not data.get("success") or not data.get("result", {}).get("data"):
            return pd.DataFrame()

        rows = data["result"]["data"]
        df = pd.DataFrame(rows)
        if df.empty:
            return pd.DataFrame()

        col_map = {
            "END_DATE": "report_date",
            "HOLDER_NAME": "shareholder_name",
            "HOLD_NUM": "holding_shares",
            "HOLD_NUM_RATIO": "holding_ratio",
            "HOLDER_MARKET_CAP": "hold_amount",
            "SHARES_TYPE": "shareholder_type",
            "HOLDER_RANK": "rank",
            "HOLD_NUM_CHANGE": "change",
        }
        df = df.rename(columns=col_map)
        if "report_date" in df.columns:
            df["report_date"] = pd.to_datetime(df["report_date"])
        if start_date:
            df = df[df["report_date"] >= pd.Timestamp(start_date)]
        if end_date:
            df = df[df["report_date"] <= pd.Timestamp(end_date)]

        for col in ["holding_shares", "holding_ratio", "hold_amount", "change"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.sort_values(by="report_date", ascending=False)
        return df
    except Exception as e:
        logging.debug(f"Failed to fetch top_shareholders for {symbol}: {e}")
        return pd.DataFrame()

def write_partition_data(combined, partition_base):
    """Write data to parquet partitions."""
    for report_date, group in combined.groupby('report_date'):
        partition_path = Path(partition_base) / f"report_date={report_date.strftime('%Y-%m-%d')}" / "data.parquet"
        existing = pd.DataFrame()
        if partition_path.exists():
            existing = pd.read_parquet(partition_path)

        merged = pd.concat([existing, group], ignore_index=True)
        merged = merged.drop_duplicates(subset=['symbol', 'report_date', 'rank'], keep='last')

        partition_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(partition_path, index=False)

def main():
    # Read first 900 symbols
    symbols_file = Path("data_cache/ml_data/factors/commercial_symbols.txt")
    all_symbols = symbols_file.read_text().strip().splitlines()[:900]
    all_symbols_normalized = [normalize_symbol(s) for s in all_symbols]

    # Get existing symbols
    import glob
    ts_files = glob.glob('data_cache/market_data/quarterly/top_shareholders/report_date=*/data.parquet')
    all_ts = []
    for f in ts_files:
        df = pd.read_parquet(f)
        all_ts.append(df)
    combined_ts = pd.concat(all_ts, ignore_index=True)
    combined_ts['report_date'] = pd.to_datetime(combined_ts['report_date'])
    combined_ts = combined_ts[(combined_ts['report_date'] >= '2023-01-01') & (combined_ts['report_date'] <= '2026-05-08')]
    existing_ts = set(combined_ts['symbol'].unique())

    # Find missing
    missing_ts = [s for s in all_symbols_normalized if s not in existing_ts]
    print(f"Total symbols in first 900: {len(all_symbols_normalized)}")
    print(f"Existing top_shareholders: {len(existing_ts)} symbols")
    print(f"Missing: {len(missing_ts)} symbols")

    if not missing_ts:
        print("No missing symbols to fetch")
        return

    # Fetch in batches
    t0 = time.time()
    batch_size = 100
    total_success = 0

    for batch_start in range(0, len(missing_ts), batch_size):
        batch = missing_ts[batch_start:batch_start + batch_size]
        results = []

        for sym in batch:
            df = fetch_top_shareholders_eastmoney(sym, "2023-01-01", "2026-05-08")
            if df is not None and not df.empty:
                df['symbol'] = sym
                results.append(df)

        if results:
            combined = pd.concat(results, ignore_index=True)
            write_partition_data(combined, "data_cache/market_data/quarterly/top_shareholders")
            total_success += len(results)

        elapsed = time.time() - t0
        print(f"Batch {batch_start//batch_size + 1}: {len(results)}/{len(batch)} succeeded in {elapsed:.0f}s")

    print(f"\nTotal time: {time.time()-t0:.0f}s")
    print(f"Total symbols processed: {total_success}")

if __name__ == "__main__":
    main()