#!/usr/bin/env python3
"""
[LEGACY] This script remains as-is for backward compatibility.
Consider migrating to CLI: analysis-v2 <domain> <subcommand>
"""

"""
1. 修复 2024 重复行
2. 并行计算 2025/2026 的 batch 因子

用法: python run_fix_and_extend.py [num_workers]
"""
import sys, os, time, subprocess, multiprocessing, pandas as pd
from pathlib import Path

PROJECT = "/Users/fengzhi/Downloads/git2/analysis_v2"
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)


def dedup_all(year: int):
    """修复指定年份所有日期的重复行"""
    import glob
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.core.config import FACTOR_CACHE_DIR

    store = FactorStore(FACTOR_CACHE_DIR)
    fixed = 0
    for f in sorted(glob.glob(f'{FACTOR_CACHE_DIR}/{year}/20*/factors.parquet')):
        df = pd.read_parquet(f)
        before = len(df)
        df = df.drop_duplicates(subset=["date", "symbol"])
        if len(df) < before:
            date = f.split("/")[-2]
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            cols = [c for c in df.columns if c not in ("date", "symbol")]
            store.merge_and_write(
                date, df, meta={"deduped": True, "factor_count": len(cols)},
                force=True, on=["date", "symbol"], preserve_old=["date", "symbol"],
            )
            fixed += 1
            print(f"  {date}: {before} -> {len(df)} rows")
    print(f"Fixed {fixed} dates in {year}")
    return fixed


def get_dates_with_data(year: int) -> list:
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


def worker_year(worker_id: int, year: int, dates: list, symbols: list):
    """Worker: 计算一个年份的一批日期"""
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
                print(f"[W{worker_id}] {date}: no results")
                continue

            date_dir = store._date_dir(date)
            existing_path = date_dir / "factors.parquet"

            # ── 健康检查：跳过已存在的正常日期 ──
            if existing_path.exists():
                existing = pd.read_parquet(existing_path)
                n_rows = len(existing)
                n_factors = len([c for c in existing.columns
                                 if c not in ("date", "symbol") and not c.startswith("raw_")])
                if n_rows >= 5000 and n_factors >= 150:
                    print(f"[W{worker_id}] {date}: SKIP ({n_rows} rows, {n_factors} factors — healthy)")
                    continue
                # 不健康：用 merge_and_write(force=True) 覆盖（锁内原子操作）
                os.remove(existing_path)

            merged = result.df

            merged = merged.drop_duplicates(subset=["date", "symbol"])
            merged["date"] = pd.to_datetime(merged["date"]).dt.strftime("%Y-%m-%d")
            meta = {
                "symbol_count": int(merged["symbol"].nunique()),
                "factor_count": len([c for c in merged.columns if c not in ("date", "symbol")]),
                "computed_by": f"worker_{year}",
            }
            store.merge_and_write(
                date, merged, meta=meta, force=True,
                on=["date", "symbol"], preserve_old=["date", "symbol"],
            )
            elapsed = time.time() - t0
            fc = meta["factor_count"]
            print(f"[W{worker_id}] {date}: {elapsed:.0f}s, {len(merged)} rows, {merged['symbol'].nunique()} stocks, {fc} factors")

        except Exception as e:
            elapsed = time.time() - t0
            print(f"[W{worker_id}] {date}: ERROR {e}")


def main():
    t0 = time.time()
    num_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4

    # Step 1: Dedup 2024
    print("=== Step 1: Dedup 2024 ===")
    dedup_all(2024)

    # Step 2: Batch compute 2025
    print("\n=== Step 2: Batch compute 2025 ===")
    symbols = get_all_symbols()
    dates_2025 = get_dates_with_data(2025)
    print(f"2025: {len(dates_2025)} dates, {len(symbols)} symbols, {num_workers} workers")

    batches = [dates_2025[i::num_workers] for i in range(num_workers)]
    batches = [b for b in batches if b]
    procs = []
    for i, batch in enumerate(batches):
        p = multiprocessing.Process(target=worker_year, args=(i, 2025, batch, symbols))
        procs.append(p)
        p.start()
    for p in procs:
        p.join()

    # Step 3: Batch compute 2026
    print("\n=== Step 3: Batch compute 2026 ===")
    dates_2026 = get_dates_with_data(2026)
    print(f"2026: {len(dates_2026)} dates, {len(symbols)} symbols, {num_workers} workers")

    batches = [dates_2026[i::num_workers] for i in range(num_workers)]
    batches = [b for b in batches if b]
    procs = []
    for i, batch in enumerate(batches):
        p = multiprocessing.Process(target=worker_year, args=(i, 2026, batch, symbols))
        procs.append(p)
        p.start()
    for p in procs:
        p.join()

    elapsed = time.time() - t0
    print(f"\nAll done: {elapsed:.0f}s ({elapsed/60:.1f} min)")


if __name__ == "__main__":
    main()
