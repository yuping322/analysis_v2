"""
快速重算 batch 因子：只跑向量化路径，跳过 individual 因子
"""
import sys, logging, time
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logging.getLogger('analysis_v2').setLevel(logging.WARNING)

import duckdb, pandas as pd
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.cache import FactorStore
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS

# Get all dates
con = duckdb.connect()
dates = [r[0] for r in con.execute("SELECT DISTINCT date::VARCHAR FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet' WHERE date >= '2026-01-06' AND date <= '2026-04-30' ORDER BY date").fetchall()]
con.close()
print(f"Dates to process: {len(dates)}")

# Get symbols (use all available)
from analysis_v2.factor_compute.runner import _get_symbols_with_data
syms = [s["symbol"] for s in _get_symbols_with_data("data_cache/market_data", min_days=60)]
print(f"Symbols: {len(syms)}")

batch_factor_list = list(_BATCH_COMPUTABLE_FACTORS)
print(f"Batch factors: {len(batch_factor_list)}")

store = FactorStore(CACHE_DIR / "factors")
t0 = time.time()

for i, date in enumerate(dates):
    date_t0 = time.time()
    init_data_source("data_cache/market_data")
    base_ds = DataSourceContext.get_data_source()
    session = SessionDataSource(base_ds, syms, end_date=date)
    DataSourceContext.set_data_source(session)
    try:
        computer = FactorComputer(factor_names=batch_factor_list)
        result = computer.compute(date, syms)
        if result.df.empty:
            print(f"[{i+1}/{len(dates)}] {date}: empty result")
        else:
            n_batch = sum(1 for c in batch_factor_list if c in result.df.columns)
            batch_nan = sum(1 for c in batch_factor_list if c in result.df.columns and result.df[c].isna().mean() > 0.5)
            # Merge into existing file without force (preserves individual factors)
            meta = {"factor_count": len([c for c in result.df.columns if c not in ("date","symbol")]),
                    "recomputed_batch": True}
            merged_df, _ = store.merge_and_write(date, result.df, meta=meta, force=False,
                                                  on=["date", "symbol"], preserve_old=["date", "symbol"])
            elapsed = time.time() - date_t0
            print(f"[{i+1}/{len(dates)}] {date}: {result.df.shape}, "
                  f"batch_cols={n_batch}, high_nan={batch_nan}, "
                  f"merged_rows={len(merged_df)}, {elapsed:.0f}s")
    except Exception as e:
        print(f"[{i+1}/{len(dates)}] {date}: ERROR - {e}")
    finally:
        DataSourceContext.set_data_source(base_ds)

total = time.time() - t0
print(f"\nDone: {len(dates)} dates in {total:.0f}s ({total/60:.1f}min)")
