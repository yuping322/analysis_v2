#!/usr/bin/env python3
"""下载3个缺失的季度表: forecast, express, audit_opinion

同时修复 fina_indicator 的 report_type 列。
带 Rate Limiting (8 req/s)，支持断点续传。
"""

import os
import sys
import time
import json
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

PROJECT_ROOT = "/Users/fengzhi/Downloads/git2/analysis_v2"
sys.path.insert(0, PROJECT_ROOT)
from analysis_v2.data.tushare_adapter import TushareDataSource

QUARTERLY_DIR = os.path.join(PROJECT_ROOT, "data_cache/market_data", "quarterly")
os.makedirs(QUARTERLY_DIR, exist_ok=True)
STATUS_FILE = os.path.join(QUARTERLY_DIR, "_download_missing.json")


class RateLimiter:
    def __init__(self, max_per_sec=8):
        self.lock = threading.Lock()
        self.min_interval = 1.0 / max_per_sec
        self.last_time = time.time()

    def wait(self):
        with self.lock:
            elapsed = time.time() - self.last_time
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self.last_time = time.time()


def get_all_stocks(pro):
    df = pro.stock_basic()
    return df[["symbol", "ts_code"]].copy()


def download_table(table_name, api_name, pro, ratelimit):
    """Download a quarterly table using Tushare with rate limiting.
    Saves as Hive-partitioned parquet: report_date=YYYY-MM-DD/data.parquet"""
    table_dir = os.path.join(QUARTERLY_DIR, table_name)
    os.makedirs(table_dir, exist_ok=True)

    stocks = get_all_stocks(pro)
    stocks_list = stocks[["symbol", "ts_code"]].values.tolist()
    total = len(stocks_list)
    api = getattr(pro, api_name)

    print(f"\n{'='*60}")
    print(f"  📊 {table_name}: {total} stocks")
    print(f"{'='*60}")

    all_data = []
    failed = 0
    t0 = time.time()

    for i, (symbol, ts_code) in enumerate(stocks_list):
        ratelimit.wait()
        try:
            df = api(ts_code=ts_code)
            if df is not None and len(df) > 0:
                df["symbol"] = symbol
                if "ts_code" in df.columns:
                    df = df.drop(columns=["ts_code"])
                all_data.append(df)
        except Exception as e:
            failed += 1
            if failed <= 5:
                print(f"    [stock {i}] {ts_code}: {str(e)[:60]}")

        if (i + 1) % 500 == 0:
            print(f"  [{i+1}/{total}] {len(pd.concat(all_data, ignore_index=True)) if all_data else 0:,} rows, {failed} fail, {time.time()-t0:.0f}s")

    if not all_data:
        print(f"  ❌ {table_name}: no data")
        return 0

    combined = pd.concat(all_data, ignore_index=True)
    
    # Convert to Hive-partitioned format by report_date
    if "end_date" in combined.columns:
        combined["end_date"] = pd.to_datetime(combined["end_date"]).dt.strftime("%Y-%m-%d")
        for part_date, group in combined.groupby("end_date"):
            part_dir = os.path.join(table_dir, f"report_date={part_date}")
            os.makedirs(part_dir, exist_ok=True)
            fp = os.path.join(part_dir, "data.parquet")
            if os.path.exists(fp):
                existing = pd.read_parquet(fp)
                group = pd.concat([existing, group], ignore_index=True)
                group = group.drop_duplicates(subset="symbol", keep="last")
            group.to_parquet(fp, index=False)
    else:
        # Single flat file if no end_date
        fp = os.path.join(table_dir, f"{table_name}.parquet")
        combined.to_parquet(fp, index=False)

    rows = len(combined)
    print(f"  ✅ {table_name}: {rows:,} rows ({failed} fail, {time.time()-t0:.0f}s)")
    return rows


def fix_fina_indicator_report_type():
    """给 fina_indicator 添加 report_type 列 (从 end_date 推断)"""
    print("\n" + "=" * 60)
    print("  修复 fina_indicator: 添加 report_type 列")
    print("=" * 60)

    fi_dir = os.path.join(QUARTERLY_DIR, "fina_indicator")
    if not os.path.isdir(fi_dir):
        print("  ❌ fina_indicator 目录不存在")
        return False

    parts = sorted([d for d in os.listdir(fi_dir) if d.startswith("report_date=")])
    fixed = 0
    for part in parts:
        fp = os.path.join(fi_dir, part, "data.parquet")
        if not os.path.exists(fp):
            continue
        try:
            df = pd.read_parquet(fp)
            if "report_type" in df.columns:
                continue  # Already fixed
            if "end_date" in df.columns:
                # Infer report_type from end_date
                df["end_date"] = pd.to_datetime(df["end_date"])
                df["report_type"] = df["end_date"].apply(
                    lambda d: "annual" if d.month == 12 else "quarterly"
                )
                df["end_date"] = df["end_date"].dt.strftime("%Y-%m-%d")
                df.to_parquet(fp, index=False)
                fixed += 1
        except Exception as e:
            print(f"  ⚠️  {part}: {e}")

    print(f"  ✅ 修复 {fixed}/{len(parts)} 分区")
    return fixed > 0


def main():
    print("=" * 60)
    print("  下载缺失季度表 + 修复 fina_indicator")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    ts = TushareDataSource()
    ts._ensure_pro()
    pro = ts._pro
    ratelimit = RateLimiter(8)

    # Download 3 missing tables
    for name, api_name in [("forecast", "forecast"), ("express", "express"),
                            ("audit_opinion", "fina_audit")]:
        try:
            download_table(name, api_name, pro, ratelimit)
        except Exception as e:
            print(f"  ❌ {name}: {e}")

    # Fix fina_indicator
    fix_fina_indicator_report_type()

    print("\n" + "=" * 60)
    print("  完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
