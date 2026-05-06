"""
并行批量计算所有日期的技术/量价因子

用法: python run_batch_all_dates.py [year] [num_workers]
示例: python run_batch_all_dates.py 2024 4
"""
import sys, os, time, subprocess, multiprocessing, pandas as pd
from pathlib import Path

PROJECT = "/Users/fengzhi/Downloads/git2/analysis_v2"
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)


def get_dates_with_data(year: int) -> list:
    """获取指定年份有交易日数据的日期列表"""
    import duckdb
    base = str(Path(PROJECT) / "data_cache" / "market_data" / "daily" / "stock_daily")
    con = duckdb.connect()
    rows = con.execute(f"""
        SELECT DISTINCT date::VARCHAR as d
        FROM '{base}/**/*.parquet'
        WHERE date >= '{year}-01-01' AND date <= '{year}-12-31'
        ORDER BY d
    """).fetchall()
    con.close()
    return [r[0] for r in rows]


def get_all_symbols() -> list:
    """获取所有有足够历史数据的股票"""
    import duckdb
    base = str(Path(PROJECT) / "data_cache" / "market_data" / "daily" / "stock_daily")
    con = duckdb.connect()
    rows = con.execute(f"""
        SELECT DISTINCT symbol
        FROM '{base}/**/*.parquet'
        GROUP BY symbol
        HAVING COUNT(DISTINCT date) >= 250
        ORDER BY symbol
    """).fetchall()
    con.close()
    return [r[0] for r in rows]


def worker(worker_id: int, dates: list, symbols: list):
    """Worker 进程 — 处理一批日期"""
    pid = os.getpid()
    print(f"[Worker-{worker_id}] PID={pid}, {len(dates)} dates, {len(symbols)} symbols")

    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.data.abstract_data_source import DataSourceContext
    from analysis_v2.data.session_cache import SessionDataSource
    from analysis_v2.factors.base import FactorRegistry
    from analysis_v2.factor_compute.config import ALL_FACTORS
    from analysis_v2.factor_compute.computer import FactorComputer
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.core.config import FACTOR_CACHE_DIR

    BATCH_CATS = {"technical", "volume", "momentum", "volatility", "return_derived"}
    batch_factors = [
        n for n in ALL_FACTORS
        if FactorRegistry.get(n) and FactorRegistry.get(n).category in BATCH_CATS
    ]

    data_dir = str(Path(PROJECT) / "data_cache" / "market_data")
    store = FactorStore(FACTOR_CACHE_DIR)

    for date in dates:
        t0 = time.time()
        try:
            init_data_source(data_dir)
            base_ds = DataSourceContext.get_data_source()
            session = SessionDataSource(base_ds, symbols, end_date=date)
            DataSourceContext.set_data_source(session)

            computer = FactorComputer(factor_names=batch_factors)
            result = computer.compute(date, symbols)
            if result.df.empty:
                print(f"[Worker-{worker_id}] {date}: no results, skipping")
                continue

            date_dir = store._date_dir(date)
            existing_path = date_dir / "factors.parquet"

            if existing_path.exists():
                existing = pd.read_parquet(existing_path)
                new_syms = set(result.df["symbol"].unique())
                old_only = existing[~existing["symbol"].isin(new_syms)]
                merged = pd.concat([old_only, result.df], ignore_index=True)
            else:
                merged = result.df

            merged["date"] = pd.to_datetime(merged["date"]).dt.strftime("%Y-%m-%d")
            meta = {
                "symbol_count": int(merged["symbol"].nunique()),
                "factor_count": len([c for c in merged.columns if c not in ("date", "symbol")]),
                "computed_by": "batch_all_dates",
            }
            store.write(date, merged, meta)

            elapsed = time.time() - t0
            print(f"[Worker-{worker_id}] {date}: {elapsed:.0f}s, {len(result.df)} rows, {result.df.symbol.nunique()} stocks")

        except Exception as e:
            elapsed = time.time() - t0
            print(f"[Worker-{worker_id}] {date}: ERROR after {elapsed:.0f}s: {e}")


def main():
    t0 = time.time()
    year = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
    num_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4

    print(f"Year: {year}, Workers: {num_workers}")

    dates = get_dates_with_data(year)
    print(f"Dates: {len(dates)} ({dates[0]} ~ {dates[-1]})")

    symbols = get_all_symbols()
    print(f"Symbols: {len(symbols)}")

    # Split dates into worker batches
    batches = [dates[i::num_workers] for i in range(num_workers)]
    batches = [b for b in batches if b]
    print(f"Batch sizes: {[len(b) for b in batches]}")

    # Launch workers
    processes = []
    for i, date_batch in enumerate(batches):
        p = multiprocessing.Process(target=worker, args=(i, date_batch, symbols))
        processes.append(p)
        p.start()

    for p in processes:
        p.join()

    elapsed = time.time() - t0
    print(f"\nAll done: {elapsed:.0f}s ({elapsed/60:.1f} min)")


if __name__ == "__main__":
    main()
