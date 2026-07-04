#!/usr/bin/env python3
"""下载季度财务数据 — 带 Rate Limiting 稳健版

使用 Tushare API 并发下载（限流 8 req/s），增量保存，支持断点续传。

特征:
- Thread-safe 限流器 (≤480 req/min)
- 每批次增量保存到 parquet
- 已完成表自动跳过
- 进度跟踪文件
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

QUARTERLY_DIR = os.path.join(PROJECT_ROOT, "data_cache", "market_data", "quarterly")
os.makedirs(QUARTERLY_DIR, exist_ok=True)
STATUS_FILE = os.path.join(QUARTERLY_DIR, "_download_status_v4.json")

# Tables to download (table_name, api_method, batch_size, workers, save_interval)
JOBS = [
    ("financial_income",      "income",        200, 6, 3),
    ("financial_balance",     "balancesheet",  200, 6, 3),
    ("financial_cashflow",    "cashflow",      200, 6, 3),
    ("fina_indicator",        "fina_indicator",200, 6, 3),
    ("top_shareholders",      "top10_holders",       500, 6, 5),
    ("top10_float_shareholders","top10_floatholders",500, 6, 5),
    ("shareholder",           "stk_holdernumber",    500, 6, 5),
    ("forecast",              "forecast",     500, 6, 5),
    ("express",               "express",      500, 6, 5),
    ("audit_opinion",         "fina_audit",   500, 6, 5),
]

# Bad tables to skip
SKIP_TABLES = {"analyst_forecast", "income_detailed", "balance_detailed",
               "cashflow_detailed", "institution_holdings", "shareholder_data",
               "goodwill", "finance_indicators"}


class RateLimiter:
    """Thread-safe rate limiter"""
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


class QuarterlyDownloader:
    def __init__(self):
        self.ts = TushareDataSource()
        self.ts._ensure_pro()
        self.pro = self.ts._pro
        self.ratelimit = RateLimiter(8)

    def get_all_stocks(self):
        df = self.pro.stock_basic()
        return df[["symbol", "ts_code"]].copy()

    def table_done(self, table_name):
        """Check if table already has data"""
        fp = os.path.join(QUARTERLY_DIR, table_name, f"{table_name}.parquet")
        return os.path.exists(fp)

    def download_table(self, table_name, api_name, batch_size=200,
                       max_workers=6, save_interval=3):
        """Download a single quarterly table"""
        if self.table_done(table_name):
            fp = os.path.join(QUARTERLY_DIR, table_name, f"{table_name}.parquet")
            df = pd.read_parquet(fp)
            print(f"  ⏭️  {table_name}: 已存在 ({len(df):,} rows), 跳过")
            return len(df)

        # Load status
        status = {}
        if os.path.exists(STATUS_FILE):
            with open(STATUS_FILE) as f:
                status = json.load(f)
        tbl_status = status.get(table_name, {})

        stocks_df = self.get_all_stocks()
        stocks_list = stocks_df[["symbol", "ts_code"]].values.tolist()
        total = len(stocks_list)

        # Resume from checkpoint
        processed = tbl_status.get("processed", 0)
        failed = tbl_status.get("failed", 0)
        prev_saved = tbl_status.get("saved", 0)

        if processed > 0 and processed < total:
            print(f"  🔄 {table_name}: 续传 ({processed}/{total} done, {failed} failed)")
            stocks_list = stocks_list[processed:]

        print(f"\n{'='*60}")
        print(f"  📊 {table_name}: {total} stocks, {batch_size}/batch")
        print(f"{'='*60}")

        all_data = []
        t0 = time.time()
        thisrun_fail = 0
        batch_num = 0
        total_batches = (len(stocks_list) + batch_size - 1) // batch_size

        for bs in range(0, len(stocks_list), batch_size):
            batch = stocks_list[bs:bs + batch_size]
            batch_num += 1

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = []
                for row in batch:
                    self.ratelimit.wait()  # Rate limit BEFORE each call
                    f = pool.submit(self._call_api, api_name, row[1])
                    futs.append((f, row[0]))

                for f, symbol in futs:
                    try:
                        df = f.result(timeout=60)
                        if df is not None and len(df) > 0:
                            df["symbol"] = symbol
                            all_data.append(df)
                    except Exception:
                        thisrun_fail += 1

            # Incremental save
            if batch_num % save_interval == 0 or bs + batch_size >= len(stocks_list):
                cumulative_saved = 0
                if all_data:
                    combined = pd.concat(all_data, ignore_index=True)
                    cumulative_saved = save_quarterly(table_name, combined)

                elapsed = time.time() - t0
                total_processed = processed + bs + len(batch)
                total_failed = failed + thisrun_fail
                rate = (total_processed - processed) / elapsed if elapsed > 0 else 0

                print(f"  [{batch_num}/{total_batches}] "
                      f"{cumulative_saved:,} rows, "
                      f"{total_failed} fail, "
                      f"{rate:.1f}/s, {elapsed:.0f}s")

                # Save checkpoint
                status[table_name] = {
                    "processed": total_processed,
                    "failed": total_failed,
                    "saved": cumulative_saved,
                    "elapsed": elapsed,
                }
                with open(STATUS_FILE, "w") as f:
                    json.dump(status, f, indent=2)

        # Final save and dedup
        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            dedup_cols = [c for c in ["symbol", "end_date", "ann_date"]
                          if c in combined.columns]
            combined = combined.drop_duplicates(subset=dedup_cols, keep="last")
            rows = save_quarterly(table_name, combined)
        else:
            rows = 0

        t_total = time.time() - t0
        total_failed = failed + thisrun_fail
        print(f"  ✅ {table_name}: {rows:,} rows ({total_failed} fail, {t_total:.0f}s)")

        # Mark done
        status[table_name] = {
            "done": True, "rows": rows, "failed": total_failed, "elapsed": t_total
        }
        with open(STATUS_FILE, "w") as f:
            json.dump(status, f, indent=2)

        return rows

    def _call_api(self, api_name, ts_code):
        """Call Tushare API with retry"""
        api = getattr(self.pro, api_name)
        for attempt in range(2):
            try:
                return api(ts_code=ts_code)
            except Exception as e:
                if attempt == 0 and "超限" in str(e):
                    time.sleep(2)
                    continue
                raise
        return None


def save_quarterly(table_name, df):
    if df is None or len(df) == 0:
        return 0
    table_dir = os.path.join(QUARTERLY_DIR, table_name)
    os.makedirs(table_dir, exist_ok=True)
    if "ts_code" in df.columns:
        df = df.drop(columns=["ts_code"], errors="ignore")
    fp = os.path.join(table_dir, f"{table_name}.parquet")
    df.to_parquet(fp, index=False)
    return len(df)


def main():
    print("=" * 60)
    print("  下载季度财务数据 (v4 — 带 Rate Limiting)")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  限流: 8 req/s (Tushare 500/min)")
    print("=" * 60)

    d = QuarterlyDownloader()
    stocks = d.get_all_stocks()
    print(f"\n  共 {len(stocks)} 只股票")

    skip_list = ", ".join(sorted(SKIP_TABLES))
    print(f"  跳过 (不可用): {skip_list}")

    ok = fail = 0
    for name, api, bs, wk, si in JOBS:
        try:
            r = d.download_table(name, api, bs, wk, si)
            if r > 0:
                ok += 1
            else:
                print(f"  ⚠️  {name}: 无数据")
                fail += 1
        except Exception as e:
            print(f"  ❌ {name}: {e}")
            fail += 1

    print(f"\n{'='*60}")
    print(f"  完成!")
    print(f"  成功: {ok}, 失败/跳过: {fail}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
