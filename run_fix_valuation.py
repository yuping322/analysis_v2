#!/usr/bin/env python3
"""
[LEGACY] This script remains as-is for backward compatibility.
Consider migrating to CLI: analysis-v2 <domain> <subcommand>
"""

"""
针对性修复 9 个 2026 日期。

策略：用 runner.py 的全量因子路径（1031 factors，包括 batch+individual）
强制 --force 重新计算这 9 个日期，确保 172 因子全部正确。
"""
import sys, os, time, multiprocessing
from pathlib import Path

PROJECT = "/Users/fengzhi/Downloads/git2/analysis_v2"
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)

TARGET_DATES = [
    "2026-03-04", "2026-03-10", "2026-03-16", "2026-03-20", "2026-03-26",
    "2026-04-08", "2026-04-14", "2026-04-20", "2026-04-24",
]


def worker_dates(dates, worker_id=0):
    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.factor_compute.runner import compute_factors
    from analysis_v2.data.abstract_data_source import DataSourceContext
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.core.config import FACTOR_CACHE_DIR

    store = FactorStore(FACTOR_CACHE_DIR)
    data_dir = str(Path(PROJECT) / "data_cache" / "market_data")
    init_data_source(data_dir)

    # Get full symbol list
    base_ds = DataSourceContext.get_data_source()
    import duckdb
    con = duckdb.connect()
    rows = con.execute("""
        SELECT DISTINCT symbol
        FROM '/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily/stock_daily/**/*.parquet'
        GROUP BY symbol
        HAVING COUNT(DISTINCT date) >= 250
        ORDER BY symbol
    """).fetchall()
    con.close()
    symbols = [r[0] for r in rows]
    print(f"[Worker {worker_id}] {len(symbols)} symbols, {len(dates)} dates")

    for date in dates:
        t0 = time.time()
        try:
            result = compute_factors(date, symbols, force=True)
            elapsed = time.time() - t0
            if result["status"] == "success":
                meta = result["meta"]
                print(f"[Worker {worker_id}] {date}: {elapsed:.0f}s, "
                      f"{meta.get('symbol_count','?')} stocks, "
                      f"{meta.get('factor_count','?')} factors ✓")
            else:
                print(f"[Worker {worker_id}] {date}: FAILED ({result.get('reason','?')})")
        except Exception as e:
            print(f"[Worker {worker_id}] {date}: ERROR {e}")


def main():
    num_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t0 = time.time()

    # Split dates across workers
    batches = [TARGET_DATES[i::num_workers] for i in range(num_workers)]
    batches = [b for b in batches if b]

    print(f"Computing {len(TARGET_DATES)} dates with {num_workers} workers")
    for i, b in enumerate(batches):
        print(f"  Worker {i}: {b}")

    procs = []
    for i, batch in enumerate(batches):
        p = multiprocessing.Process(target=worker_dates, args=(batch, i))
        procs.append(p)
        p.start()

    for p in procs:
        p.join()

    print(f"\nAll done: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
