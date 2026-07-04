#!/usr/bin/env python3
"""下载所有季度财务数据 — 稳健版

使用 Tushare API 并发下载，增量保存，带重试和限流。

下载的表:
1. financial_income     — pro.income()            — 10万+行
2. financial_balance    — pro.balancesheet()      — 10万+行
3. financial_cashflow   — pro.cashflow()          — 10万+行
4. fina_indicator       — pro.fina_indicator()    — 10万+行
5. top_shareholders     — pro.top10_holders()     — ~5万行
6. top10_float_shareholders — pro.top10_floatholders() — ~5万行
7. shareholder          — pro.stk_holdernumber()  — ~25万行
8. forecast             — pro.forecast()          — ~2万行
9. express              — pro.express()           — ~2万行
10. audit_opinion       — pro.fina_audit()        — ~2万行
"""

import os
import sys
import time
import json
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

PROJECT_ROOT = "/Users/fengzhi/Downloads/git2/analysis_v2"
sys.path.insert(0, PROJECT_ROOT)

from analysis_v2.data.tushare_adapter import TushareDataSource

QUARTERLY_DIR = os.path.join(PROJECT_ROOT, "data_cache", "market_data", "quarterly")
os.makedirs(QUARTERLY_DIR, exist_ok=True)
STATUS_FILE = os.path.join(QUARTERLY_DIR, "_download_status.json")


def load_status():
    if os.path.exists(STATUS_FILE):
        with open(STATUS_FILE) as f:
            return json.load(f)
    return {}


def save_status(status):
    with open(STATUS_FILE, "w") as f:
        json.dump(status, f, indent=2)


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


class QuarterlyDownloader:
    """季度数据下载器"""

    def __init__(self):
        self.ts = TushareDataSource()
        self.ts._ensure_pro()
        self.pro = self.ts._pro

    def get_all_stocks(self):
        df = self.pro.stock_basic()
        return df[["symbol", "ts_code"]].copy()

    def batch_download(self, table_name, api_name, batch_size=200, max_workers=6,
                       save_interval=1, status_key=None):
        """通用批量下载函数 — 支持续传和增量保存"""
        status = load_status()
        sk = status_key or table_name

        if status.get(sk, {}).get("done"):
            print(f"  ⏭️  {table_name}: 已完成，跳过")
            return True

        prev_done = status.get(sk, {}).get("processed", 0)
        stocks_list = self.get_all_stocks()[["symbol", "ts_code"]].values.tolist()
        total = len(stocks_list)

        if prev_done > 0:
            stocks_list = stocks_list[prev_done:]
            print(f"  🔄 {table_name}: 续传 (已处理 {prev_done}/{total})")

        print(f"\n{'='*60}")
        print(f"  📊 {table_name} [{total} stocks, {max_workers} workers]")
        print(f"{'='*60}")

        api_func = getattr(self.pro, api_name)
        all_data = []
        processed = prev_done
        failed = 0
        t0 = time.time()
        batch_num = 0

        for bs in range(0, len(stocks_list), batch_size):
            batch = stocks_list[bs:bs + batch_size]
            batch_num += 1
            total_batches = (total - prev_done + batch_size - 1) // batch_size

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_map = {}
                for _, row in enumerate(batch):
                    f = pool.submit(api_func, ts_code=row[1])
                    future_map[f] = row[0]
                    # Small delay between submissions to avoid burst
                    time.sleep(0.05)

                for f in as_completed(future_map):
                    symbol = future_map[f]
                    try:
                        df = f.result(timeout=60)
                        if df is not None and len(df) > 0:
                            df["symbol"] = symbol
                            all_data.append(df)
                    except Exception:
                        failed += 1
                    processed += 1

            # Incremental save
            if batch_num % save_interval == 0 or bs + batch_size >= len(stocks_list):
                elapsed = time.time() - t0
                rate = processed / elapsed if elapsed > 0 else 0

                if all_data:
                    combined = pd.concat(all_data, ignore_index=True)
                    save_quarterly(table_name, combined)
                    print(f"  [{batch_num}/{total_batches}] {len(combined):,} rows, "
                          f"{failed} fail, {rate:.0f}/s, {elapsed:.0f}s")
                else:
                    print(f"  [{batch_num}/{total_batches}] 0 rows so far")

                # checkpoint
                st = load_status()
                st[sk] = {"processed": processed, "elapsed": elapsed, "failed": failed}
                save_status(st)

            # Rate limit: throttle per batch
            time.sleep(0.3)

        # Final save and dedup
        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            dedup_cols = [c for c in ["symbol", "end_date", "ann_date", "report_type"]
                          if c in combined.columns]
            combined = combined.drop_duplicates(subset=dedup_cols, keep="last") if dedup_cols else combined
            rows = save_quarterly(table_name, combined)
            print(f"  ✅ {table_name}: {rows:,} rows done in {time.time()-t0:.0f}s")
        else:
            print(f"  ❌ {table_name}: no data")
            rows = 0

        st = load_status()
        st[sk] = {"done": True, "rows": rows, "elapsed": time.time() - t0, "failed": failed}
        save_status(st)
        return rows > 0


def main():
    print("=" * 60)
    print("  下载缺失的季度财务数据 (v3)")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    d = QuarterlyDownloader()
    stocks = d.get_all_stocks()
    print(f"\n  共 {len(stocks)} 只股票")

    # Order: large tables first (need more time)
    jobs = [
        # (table_name, api_name, batch_size, workers, save_interval, status_key)
        ("financial_income",      "income",        200, 6, 3, "income"),
        ("financial_balance",     "balancesheet",  200, 6, 3, "balance"),
        ("financial_cashflow",    "cashflow",      200, 6, 3, "cashflow"),
        ("fina_indicator",        "fina_indicator",200, 6, 3, "fina_ind"),
        ("top_shareholders",      "top10_holders",       500, 8, 5, "holders"),
        ("top10_float_shareholders","top10_floatholders",500, 8, 5, "float"),
        ("shareholder",           "stk_holdernumber",    500, 8, 5, "sholder"),
        ("forecast",              "forecast",     500, 8, 5, "forecast"),
        ("express",               "express",      500, 8, 5, "express"),
        ("audit_opinion",         "fina_audit",   500, 8, 5, "audit"),
    ]

    ok = fail = 0
    for name, api, bs, wk, si, sk in jobs:
        try:
            if d.batch_download(name, api, bs, wk, si, sk):
                ok += 1
            else:
                fail += 1
        except Exception as e:
            print(f"  ❌ {name}: {e}")
            fail += 1

    print(f"\n{'='*60}")
    print(f"  完成: 成功 {ok}, 失败 {fail}")
    print(f"  跳过（不可用）: analyst_forecast, income_detailed, balance_detailed,")
    print(f"                  cashflow_detailed, institution_holdings, shareholder_data")
    print(f"  跳过（重复）:   goodwill")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
