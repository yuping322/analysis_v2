#!/usr/bin/env python3
"""下载 3 个缺失季度表: forecast, express, audit_opinion
增量保存: 每 500 只股票写入一次 Hive 分区，支持断点续传

用法:
    uv run python3 scripts/debug/download_missing_tables.py [table_name]

如果不指定 table_name，依次下载全部 3 个表。
"""

import os, sys, time, json, threading, argparse
import pandas as pd

PROJECT_ROOT = "/Users/fengzhi/Downloads/git2/analysis_v2"
sys.path.insert(0, PROJECT_ROOT)
QUARTERLY_DIR = os.path.join(PROJECT_ROOT, "data_cache/market_data/quarterly")

from analysis_v2.data.tushare_adapter import TushareDataSource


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


def flush_to_partitions(all_data, table_dir, end_date_col="end_date"):
    """将积累的数据写入 Hive 分区"""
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
            # Append to existing partition
            if os.path.exists(fp):
                existing = pd.read_parquet(fp)
                group = pd.concat([existing, group], ignore_index=True)
            group.to_parquet(fp, index=False)
        return len(combined)
    else:
        fp = os.path.join(table_dir, f"{os.path.basename(table_dir)}.parquet")
        combined.to_parquet(fp, index=False)
        return len(combined)


def download_table(table_name, api_name, pro, stocks_list, rl):
    """下载一个表，增量保存"""
    print(f"\n{'=' * 60}")
    print(f"  ▶ 下载 {table_name} (API: {api_name})")
    print(f"{'=' * 60}")

    table_dir = os.path.join(QUARTERLY_DIR, table_name)
    os.makedirs(table_dir, exist_ok=True)

    status_file = os.path.join(QUARTERLY_DIR, f"_download_{table_name}.json")

    # Check resume point
    processed = 0
    if os.path.exists(status_file):
        try:
            with open(status_file) as f:
                s = json.load(f)
                processed = s.get("processed", 0)
            print(f"  📋 从 {processed}/{len(stocks_list)} 续传")
        except:
            pass

    t0 = time.time()
    batch = []
    total_rows = 0
    resume_rows = 0

    # Count existing rows (resume safety)
    existing_parts = [d for d in os.listdir(table_dir) if d.startswith("report_date=")]
    if existing_parts:
        for part in sorted(existing_parts):
            fp = os.path.join(table_dir, part, "data.parquet")
            if os.path.exists(fp):
                try:
                    df = pd.read_parquet(fp)
                    resume_rows += len(df)
                except:
                    pass
        if resume_rows > 0:
            print(f"  📊 已有 {len(existing_parts)} 分区, {resume_rows} 行")

    # Download loop
    for i, (symbol, ts_code) in enumerate(stocks_list):
        if i < processed:
            continue

        rl.wait()
        try:
            api_func = getattr(pro, api_name)
            df = api_func(ts_code=ts_code)
            if df is not None and len(df) > 0:
                df["symbol"] = symbol
                batch.append(df)
        except Exception as e:
            pass  # Tushare silently fails for stocks without data

        # Flush every 500 stocks
        if (i + 1) % 500 == 0:
            rows = flush_to_partitions(batch, table_dir)
            total_rows += rows
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            eta = (len(stocks_list) - i - 1) / rate if rate > 0 else 0
            print(f"  [{i+1}/{len(stocks_list)}] {total_rows + resume_rows} rows, {elapsed:.0f}s, ~{eta:.0f}s left")
            with open(status_file, "w") as f:
                json.dump({"processed": i + 1}, f)

    # Final flush
    total_rows += flush_to_partitions(batch, table_dir)
    total_rows += resume_rows

    elapsed = time.time() - t0
    print(f"  ✅ {table_name}: {total_rows:,} rows total in {elapsed:.0f}s")

    if os.path.exists(status_file):
        os.remove(status_file)

    return total_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("table", nargs="?", choices=["forecast", "express", "audit_opinion"])
    args = parser.parse_args()

    print("=" * 60)
    print("  下载缺失季度数据")
    print(f"  时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    ts = TushareDataSource()
    ts._ensure_pro()
    pro = ts._pro
    print("  ✅ Tushare 连接成功")

    stocks_df = pro.stock_basic()
    stocks_list = stocks_df[["symbol", "ts_code"]].values.tolist()
    print(f"  📊 共 {len(stocks_list)} 只股票")

    rl = RateLimiter(8)

    configs = [
        ("forecast", "forecast"),
        ("express", "express"),
        ("audit_opinion", "fina_audit"),
    ]

    if args.table:
        configs = [c for c in configs if c[0] == args.table]

    for table_name, api_name in configs:
        try:
            download_table(table_name, api_name, pro, stocks_list, rl)
        except KeyboardInterrupt:
            print(f"\n  ⚠️  中断于 {table_name}")
            break
        except Exception as e:
            print(f"\n  ❌ {table_name} 失败: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'=' * 60}")
    print("  完成")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
