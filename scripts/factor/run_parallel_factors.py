"""
并行全量因子计算
用法: python run_parallel_factors.py <date> <csv_path> [num_workers]
示例: python run_parallel_factors.py 2024-01-02 data_cache/ml_data/factors/2024/factors_20240102.csv 4
"""
import sys, os, time, multiprocessing, pandas as pd
from pathlib import Path

PROJECT = "/Users/fengzhi/Downloads/git2/analysis_v2"
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)


def worker(batch_id: int, symbols_str: str, date: str, data_dir: str):
    """每个进程的worker函数"""
    symbols = symbols_str.split(",")
    pid = os.getpid()
    print(f"[Worker-{batch_id}] PID={pid} computing {len(symbols)} symbols for {date}")

    from analysis_v2.factor_compute.computer import FactorComputer
    from analysis_v2.factor_compute.config import ALL_FACTORS
    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.data.abstract_data_source import DataSourceContext
    from analysis_v2.data.session_cache import SessionDataSource
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.core.config import FACTOR_CACHE_DIR, CACHE_DIR

    init_data_source(data_dir)
    base_ds = DataSourceContext.get_data_source()
    session = SessionDataSource(base_ds, symbols, end_date=date)
    DataSourceContext.set_data_source(session)

    computer = FactorComputer(factor_names=ALL_FACTORS)
    result = computer.compute(date, symbols)

    if result.df.empty:
        print(f"[Worker-{batch_id}] No factors computed")
        return []

    print(f"[Worker-{batch_id}] {len(result.df)} rows, {len(result.errors)} errors")
    if result.errors:
        for e in result.errors[:5]:
            print(f"  Error: {e}")

    store = FactorStore(FACTOR_CACHE_DIR)
    date_dir = store._date_dir(date)
    date_dir.mkdir(parents=True, exist_ok=True)

    batch_file = date_dir / f"factors.batch_{batch_id}.parquet"
    result.df.to_parquet(batch_file, index=False, compression="snappy")
    print(f"[Worker-{batch_id}] Saved to {batch_file}")
    return []


def merge_batches(date: str, num_batches: int, symbols_new: set):
    """合并所有batch文件到最终的factors.parquet，保留已有数据"""
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.core.config import FACTOR_CACHE_DIR

    store = FactorStore(FACTOR_CACHE_DIR)
    date_dir = store._date_dir(date)

    # 读取已有数据
    existing_path = date_dir / "factors.parquet"
    if existing_path.exists():
        existing = pd.read_parquet(existing_path)
        print(f"  Existing: {len(existing)} rows, {existing['symbol'].nunique()} stocks")
        old_cols = [c for c in existing.columns if c not in ("date", "symbol")]
        print(f"  Existing factors: {len(old_cols)} ({old_cols[:5]}...)")
    else:
        existing = pd.DataFrame()
        print("  No existing factor file")

    # 读取batch文件
    dfs = []
    for i in range(num_batches):
        path = date_dir / f"factors.batch_{i}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            dfs.append(df)
            path.unlink()
            print(f"  Loaded batch {i}: {len(df)} rows, {df['symbol'].nunique()} stocks, {len([c for c in df.columns if c not in ('date','symbol')])} factors")

    if not dfs and existing.empty:
        print("No batch files and no existing data!")
        return

    # 合并新数据
    new_data = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    if not new_data.empty:
        new_data = new_data.drop_duplicates(subset=["date", "symbol"])

    # 合并新旧: 新批次覆盖已有符号，其他保留
    if not existing.empty and not new_data.empty:
        new_syms = set(new_data["symbol"].unique())
        old_only = existing[~existing["symbol"].isin(new_syms)]
        merged = pd.concat([old_only, new_data], ignore_index=True)
    elif not new_data.empty:
        merged = new_data
    else:
        merged = existing

    factor_cols = [c for c in merged.columns if c not in ("date", "symbol")]
    meta = {
        "symbol_count": int(merged["symbol"].nunique()),
        "factor_count": len(factor_cols),
        "computed_by": "parallel_runner",
    }
    store.write(date, merged, meta)
    print(f"Merged: {len(merged)} rows, {merged['symbol'].nunique()} stocks, {len(factor_cols)} factors")


if __name__ == "__main__":
    t0 = time.time()

    date = sys.argv[1]
    csv_path = sys.argv[2]
    num_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4

    data_dir = str(Path(PROJECT) / "data_cache" / "market_data")
    if not os.path.exists(data_dir):
        print(f"Data dir not found: {data_dir}")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    raw_symbols = df["instrument"].unique().tolist()
    symbols = sorted(set(
        s.replace(".XSHE", ".SZ").replace(".XSHG", ".SH") for s in raw_symbols
    ))
    print(f"Symbols: {len(raw_symbols)} raw → {len(symbols)} after conversion")
    print(f"Date: {date}, Workers: {num_workers}")

    batches = [symbols[i::num_workers] for i in range(num_workers)]
    batches = [b for b in batches if b]
    batch_strs = [",".join(b) for b in batches]
    print(f"Batches: {[len(b) for b in batches]}")

    processes = []
    for i, bs in enumerate(batch_strs):
        p = multiprocessing.Process(target=worker, args=(i, bs, date, data_dir))
        processes.append(p)
        p.start()

    for p in processes:
        p.join()

    print("\n--- Merging batch files ---")
    merge_batches(date, len(batch_strs), set(symbols))

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s ({elapsed/60:.1f} min)")
