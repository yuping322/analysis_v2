#!/usr/bin/env python3
"""
下载缺失季度表: express, audit_opinion
使用 Tushare 原生 timeout，不作 ThreadPoolExecutor 包装（避免积累挂起线程）

用法:
    ./.venv/bin/python3 -u scripts/debug/download_missing_data.py express
    ./.venv/bin/python3 -u scripts/debug/download_missing_data.py audit_opinion
"""

import os, sys, time, json, argparse
import pandas as pd

PROJECT_ROOT = "/Users/fengzhi/Downloads/git2/analysis_v2"
sys.path.insert(0, PROJECT_ROOT)
QUARTERLY_DIR = os.path.join(PROJECT_ROOT, "data_cache/market_data/quarterly")
os.makedirs(QUARTERLY_DIR, exist_ok=True)

import tushare as ts

TABLE_CONFIGS = {
    "express":      {"api": "express",     "end_date_col": "end_date"},
    "audit_opinion":{"api": "fina_audit",  "end_date_col": "end_date"},
}


def flush_partitions(all_data, table_dir, end_date_col="end_date"):
    """Flush accumulated data to Hive partitions"""
    if not all_data:
        return 0
    combined = pd.concat(all_data, ignore_index=True)
    all_data.clear()

    if end_date_col in combined.columns:
        combined[end_date_col] = pd.to_datetime(combined[end_date_col], errors="coerce")
        for report_date, group in combined.groupby(combined[end_date_col].dt.strftime("%Y-%m-%d")):
            part_dir = os.path.join(table_dir, f"report_date={report_date}")
            os.makedirs(part_dir, exist_ok=True)
            fp = os.path.join(part_dir, "data.parquet")
            if os.path.exists(fp):
                existing = pd.read_parquet(fp)
                group = pd.concat([existing, group], ignore_index=True)
            group.to_parquet(fp, index=False)
        return len(combined)
    else:
        fp = os.path.join(table_dir, f"{os.path.basename(table_dir)}.parquet")
        combined.to_parquet(fp, index=False)
        return len(combined)


def download_table(table_name, table_config, pro, stocks_list):
    """下载一个表 - 使用 Tushare 原生 timeout 控制"""
    api_name = table_config["api"]
    end_date_col = table_config["end_date_col"]

    print(f"\n{'=' * 60}")
    print(f"  Downloading: {table_name} (API: {api_name})")
    print(f"{'=' * 60}")

    table_dir = os.path.join(QUARTERLY_DIR, table_name)
    os.makedirs(table_dir, exist_ok=True)

    status_file = os.path.join(QUARTERLY_DIR, f"_download_{table_name}.json")
    skip_file = os.path.join(QUARTERLY_DIR, f"_errors_{table_name}.json")

    # Load skip list
    skip_ts_codes = set()
    if os.path.exists(skip_file):
        try:
            with open(skip_file) as f:
                skip_ts_codes = set(json.load(f))
            print(f"  Skipping {len(skip_ts_codes)} known-bad stocks")
        except:
            pass

    # Resume point
    processed = 0
    if os.path.exists(status_file):
        try:
            with open(status_file) as f:
                processed = json.load(f).get("processed", 0)
            print(f"  Resuming from {processed}/{len(stocks_list)}")
        except:
            pass

    # Count existing partitions
    existing_parts = [d for d in os.listdir(table_dir) if d.startswith("report_date=")]
    print(f"  Existing: {len(existing_parts)} partitions")

    api_func = getattr(pro, api_name)

    t0 = time.time()
    batch = []
    total_rows = 0
    error_count = 0
    last_checkpoint = processed

    for i, (symbol, ts_code) in enumerate(stocks_list):
        if i < processed:
            continue
        if ts_code in skip_ts_codes:
            continue

        # Rate limit: ~7 req/s (under Tushare 500 req/min = ~8.3 req/s)
        if i > 0:
            elapsed_since_start = time.time() - t0
            expected_elapsed = (i - processed) / 7.0
            if elapsed_since_start < expected_elapsed:
                time.sleep(expected_elapsed - elapsed_since_start)

        try:
            df = api_func(ts_code=ts_code)
            if df is not None and len(df) > 0:
                df["symbol"] = symbol
                batch.append(df)
        except Exception as e:
            error_count += 1
            skip_ts_codes.add(ts_code)
            with open(skip_file, "w") as f:
                json.dump(list(skip_ts_codes), f)
            if error_count <= 3:
                print(f"  ERROR [{i}] {ts_code}: {type(e).__name__}")
            elif error_count == 5:
                print(f"  ... {error_count} errors so far")
            elif error_count % 10 == 0:
                print(f"  ... {error_count} errors, last: {ts_code}")

        # Checkpoint every 500 stocks (or every 100 near the end)
        should_checkpoint = (i + 1) % 500 == 0 or (i >= len(stocks_list) - 1000 and (i + 1) % 100 == 0)
        if should_checkpoint and i != last_checkpoint:
            rows = sum(len(d) for d in batch) if batch else 0
            elapsed = time.time() - t0
            rate = (i - processed + 1) / elapsed if elapsed > 0 else 0
            eta = (len(stocks_list) - i - 1) / rate if rate > 0 else 0
            print(f"  [{i+1}/{len(stocks_list)}] {total_rows + rows} rows, {elapsed:.0f}s, ~{eta:.0f}s left, {error_count} err")
            last_checkpoint = i

            # Flush + save status
            if batch:
                total_rows += flush_partitions(batch, table_dir, end_date_col)
            with open(status_file, "w") as f:
                json.dump({"processed": i + 1}, f)

    # Final flush
    total_rows += flush_partitions(batch, table_dir, end_date_col)

    # Count ALL rows (including existing partitions)
    all_partitions = sorted([d for d in os.listdir(table_dir) if d.startswith("report_date=")])
    grand_total = total_rows
    for part in all_partitions:
        fp = os.path.join(table_dir, part, "data.parquet")
        if os.path.exists(fp):
            try:
                grand_total += len(pd.read_parquet(fp))
            except:
                pass

    elapsed = time.time() - t0
    print(f"\n  {'=' * 50}")
    print(f"  COMPLETED: {table_name}")
    print(f"  Total rows: {grand_total:,}")
    print(f"  Partitions: {len(all_partitions)}")
    print(f"  New rows downloaded: {total_rows:,}")
    print(f"  Time: {elapsed:.0f}s")
    print(f"  Errors: {error_count}")
    print(f"  {'=' * 50}")

    if os.path.exists(status_file):
        os.remove(status_file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("table", choices=["express", "audit_opinion"])
    args = parser.parse_args()

    print("=" * 60)
    print(f"  Download: {args.table}")
    print(f"  Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # Direct Tushare connection with 15s HTTP timeout
    import os as _os
    token = _os.environ.get("ANALYSIS_TUSHARE_TOKEN") or None
    if not token:
        sys.exit(1)
    pro = ts.pro_api(token=token, timeout=15)
    print("  Connected with 15s timeout")

    stocks_df = pro.stock_basic()
    stocks_list = stocks_df[["symbol", "ts_code"]].values.tolist()
    print(f"  Stocks: {len(stocks_list)}")

    table_config = TABLE_CONFIGS[args.table]
    download_table(args.table, table_config, pro, stocks_list)

    print(f"\n{'=' * 60}")
    print(f"  Done: {args.table}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
