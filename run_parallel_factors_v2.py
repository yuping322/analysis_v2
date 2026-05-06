"""
并行全量因子计算 v2 - 按因子类别拆分，每个进程算全部股票的部分因子

用法: python run_parallel_factors_v2.py 2024-01-02 data_cache/ml_data/factors/2024/factors_20240102.csv
"""
import sys, os, time, multiprocessing, json, pandas as pd
from pathlib import Path

PROJECT = "/Users/fengzhi/Downloads/git2/analysis_v2"
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)


def get_factor_groups():
    """获取按类别分组的因子列表"""
    from analysis_v2.factors import FactorRegistry
    from analysis_v2.factor_compute.config import _load_all_registered_factors
    
    all_factors = _load_all_registered_factors()
    by_category = {}
    for fname in all_factors:
        inst = FactorRegistry.get(fname)
        if inst and inst.category:
            by_category.setdefault(inst.category, []).append(fname)
    return by_category


def get_groups_for_parallel():
    """将因子分成4组，每组运行时间相近"""
    by_cat = get_factor_groups()
    
    # 估算每组耗时 (基于之前的测试)
    ESTIMATED_TIME = {
        'technical': 0.5, 'valuation': 2.2, 'volatility': 1.2, 'return_derived': 0.0,
        'volume': 0.2, 'momentum': 0.3, 'candlestick': 0.1, 'trend_efficiency': 2.1,
        'money_flow': 0.0, 'price_position': 0.4, 'gs_quant': 1.8, 'barra': 0.9,
        'growth': 0.0, 'talib': 0.3, 'financial': 1.7, 'quality': 2.0,
        'sentiment': 0.1, 'signal': 1.3, 'custom': 0.1,
        'industry': 0.3, 'multi_factor': 0.1, 'risk_factors': 0.5,
        'alpha101': 25.8, 'alpha191': 11.6,
        'qlib': 0.0, 'northbound': 0.0, 'events': 0.0, 'analyst': 0.0, 'ai_gen': 0.0,
    }
    
    # 按耗时降序排列
    cats = sorted(by_cat.items(), key=lambda x: -ESTIMATED_TIME.get(x[0], 0))
    
    groups = [[] for _ in range(4)]
    group_times = [0.0] * 4
    
    for cat, factors in cats:
        if not factors:
            continue
        if ESTIMATED_TIME.get(cat, 0) == 0:
            # 0耗时类别分给第一组
            groups[0].extend(factors)
            continue
        # 分给当前最空闲的组
        idx = min(range(4), key=lambda i: group_times[i])
        groups[idx].extend(factors)
        group_times[idx] += ESTIMATED_TIME.get(cat, 1) * len(factors)
    
    return groups, group_times


def worker(group_id: int, factor_list: list, symbols: list, date: str, data_dir: str):
    """单个worker - 计算一组因子"""
    pid = os.getpid()
    print(f"[Worker-{group_id}] PID={pid}, {len(factor_list)} factors, {len(symbols)} symbols")

    from analysis_v2.factor_compute.computer import FactorComputer
    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.data.abstract_data_source import DataSourceContext
    from analysis_v2.data.session_cache import SessionDataSource
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.core.config import FACTOR_CACHE_DIR

    init_data_source(data_dir)
    base_ds = DataSourceContext.get_data_source()
    session = SessionDataSource(base_ds, symbols, end_date=date)
    DataSourceContext.set_data_source(session)

    computer = FactorComputer(factor_names=factor_list)
    t0 = time.time()
    result = computer.compute(date, symbols)
    elapsed = time.time() - t0

    if result.df.empty:
        print(f"[Worker-{group_id}] No factors computed!")
        return

    factor_cols = [c for c in result.df.columns if c not in ("date", "symbol")]
    print(f"[Worker-{group_id}] {elapsed:.0f}s, {len(result.df)} rows, {len(factor_cols)} factors, {len(result.errors)} errors")

    store = FactorStore(FACTOR_CACHE_DIR)
    date_dir = store._date_dir(date)
    date_dir.mkdir(parents=True, exist_ok=True)
    
    batch_file = date_dir / f"factors.group_{group_id}.parquet"
    result.df.to_parquet(batch_file, index=False, compression="snappy")
    print(f"[Worker-{group_id}] Saved: {batch_file}")


def merge_results(date: str, num_groups: int, all_factors_count: int):
    """合并所有group文件到最终的factors.parquet"""
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.core.config import FACTOR_CACHE_DIR

    store = FactorStore(FACTOR_CACHE_DIR)
    date_dir = store._date_dir(date)
    
    existing_path = date_dir / "factors.parquet"
    if existing_path.exists():
        existing = pd.read_parquet(existing_path)
        old_cols = [c for c in existing.columns if c not in ("date", "symbol")]
        print(f"Existing: {len(existing)} rows, {len(old_cols)} factors")
    else:
        existing = pd.DataFrame()
        print("No existing data")

    # 读取所有group文件
    dfs = []
    for i in range(num_groups):
        path = date_dir / f"factors.group_{i}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            gcols = [c for c in df.columns if c not in ("date", "symbol")]
            dfs.append(df)
            path.unlink()
            print(f"Group {i}: {len(df)} rows, {len(gcols)} factors")

    if not dfs and existing.empty:
        print("Nothing to merge!")
        return

    # 合并新数据
    new_data = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    if not new_data.empty:
        new_data = new_data.drop_duplicates(subset=["date", "symbol"])

    # 合并新旧: 新数据覆盖旧数据中相同symbol的行
    if not existing.empty and not new_data.empty:
        new_syms = set(new_data["symbol"].unique())
        old_only = existing[~existing["symbol"].isin(new_syms)]
        merged = pd.concat([old_only, new_data], ignore_index=True)
        print(f"Merged: {len(old_only)} old + {len(new_data)} new = {len(merged)} rows")
    elif not new_data.empty:
        merged = new_data
        print(f"New only: {len(merged)} rows")
    else:
        merged = existing
        print(f"Old only: {len(merged)} rows")

    factor_cols = [c for c in merged.columns if c not in ("date", "symbol")]
    meta = {
        "symbol_count": int(merged["symbol"].nunique()),
        "factor_count": len(factor_cols),
        "computed_by": "parallel_v2",
    }
    store.write(date, merged, meta)
    print(f"\nFinal: {len(merged)} rows, {merged['symbol'].nunique()} stocks, {len(factor_cols)} factors")


if __name__ == "__main__":
    t0 = time.time()
    date = sys.argv[1] if len(sys.argv) > 1 else "2024-01-02"
    csv_path = sys.argv[2] if len(sys.argv) > 2 else "data_cache/ml_data/factors/2024/factors_20240102.csv"

    data_dir = str(Path(PROJECT) / "data_cache" / "market_data")

    # 读取股票
    df = pd.read_csv(csv_path)
    symbols = sorted(set(
        s.replace(".XSHE", ".SZ").replace(".XSHG", ".SH")
        for s in df["instrument"].unique()
    ))
    print(f"Symbols: {len(symbols)}")

    # 获取因子分组
    groups, group_times = get_groups_for_parallel()
    for i, g in enumerate(groups):
        print(f"Group {i}: {len(g)} factors (est. {group_times[i]:.0f}s)")

    # 启动worker
    processes = []
    for i, flist in enumerate(groups):
        if not flist:
            continue
        p = multiprocessing.Process(
            target=worker,
            args=(i, flist, symbols, date, data_dir),
        )
        processes.append(p)
        p.start()

    for p in processes:
        p.join()

    print("\n--- Merging ---")
    total_factors = sum(len(g) for g in groups)
    merge_results(date, len(processes), total_factors)

    elapsed = time.time() - t0
    print(f"\nTotal: {elapsed:.0f}s ({elapsed/60:.1f} min)")
