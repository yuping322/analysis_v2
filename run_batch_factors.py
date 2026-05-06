"""
批量计算全量技术/量价因子（向量化路径）

用法: python run_batch_factors.py <date> <csv_path>
示例: python run_batch_factors.py 2024-01-02 data_cache/ml_data/factors/2024/factors_20240102.csv
"""
import sys, os, time, pandas as pd
from pathlib import Path

PROJECT = "/Users/fengzhi/Downloads/git2/analysis_v2"
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)


def main():
    t0 = time.time()
    date = sys.argv[1] if len(sys.argv) > 1 else "2024-01-02"
    csv_path = sys.argv[2] if len(sys.argv) > 2 else "data_cache/ml_data/factors/2024/factors_20240102.csv"

    # 读取股票
    csv = pd.read_csv(csv_path)
    symbols = sorted(set(
        s.replace(".XSHE", ".SZ").replace(".XSHG", ".SH")
        for s in csv["instrument"].unique()
    ))
    print(f"Symbols: {len(symbols)}, Date: {date}")

    # 初始化数据源
    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.data.abstract_data_source import DataSourceContext
    from analysis_v2.data.session_cache import SessionDataSource

    data_dir = str(Path(PROJECT) / "data_cache" / "market_data")
    init_data_source(data_dir)
    base_ds = DataSourceContext.get_data_source()
    session = SessionDataSource(base_ds, symbols, end_date=date)
    DataSourceContext.set_data_source(session)

    # 只算 batch 可覆盖的因子（技术/量价，148个）
    from analysis_v2.factors.base import FactorRegistry
    from analysis_v2.factor_compute.config import ALL_FACTORS
    from analysis_v2.factor_compute.computer import FactorComputer

    BATCH_CATS = {"technical", "volume", "momentum", "volatility", "return_derived"}
    batch_factors = [
        n for n in ALL_FACTORS
        if FactorRegistry.get(n) and FactorRegistry.get(n).category in BATCH_CATS
    ]
    print(f"Computing {len(batch_factors)} batch factors...")

    t1 = time.time()
    computer = FactorComputer(factor_names=batch_factors)
    result = computer.compute(date, symbols)
    compute_time = time.time() - t1

    batch_cols = [c for c in result.df.columns if c not in ("date", "symbol")]
    print(f"Compute: {compute_time:.0f}s, {len(result.df)} rows, {len(batch_cols)} factors, {len(result.errors)} errors")

    # 合并已有文件
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.core.config import FACTOR_CACHE_DIR

    store = FactorStore(FACTOR_CACHE_DIR)
    date_dir = store._date_dir(date)

    existing_path = date_dir / "factors.parquet"
    if existing_path.exists():
        existing = pd.read_parquet(existing_path)
        old_cols = [c for c in existing.columns if c not in ("date", "symbol")]
        print(f"Existing: {len(existing)} rows, {len(old_cols)} factors")

        # 新批次覆盖旧数据中相同symbol的行
        new_syms = set(result.df["symbol"].unique())
        old_only = existing[~existing["symbol"].isin(new_syms)]
        merged = pd.concat([old_only, result.df], ignore_index=True)
        print(f"Merged: {len(old_only)} old + {len(result.df)} new = {len(merged)} rows")
    else:
        merged = result.df
        print(f"New file: {len(merged)} rows")

    # 统一日期格式
    merged["date"] = pd.to_datetime(merged["date"]).dt.strftime("%Y-%m-%d")

    # 写入
    meta = {
        "symbol_count": int(merged["symbol"].nunique()),
        "factor_count": len([c for c in merged.columns if c not in ("date", "symbol")]),
        "computed_by": "batch_runner",
    }
    store.write(date, merged, meta)

    total = time.time() - t0
    factor_count = len([c for c in merged.columns if c not in ("date", "symbol")])
    print(f"\nDone: {total:.0f}s ({total/60:.1f} min)")
    print(f"Result: {len(merged)} rows, {merged['symbol'].nunique()} stocks, {factor_count} factors")


if __name__ == "__main__":
    main()
