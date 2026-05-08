"""快速重算 batch 因子 - 使用 merge_and_write 安全合并"""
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

FACTOR_DIR = CACHE_DIR / "factors"
queue_path = FACTOR_DIR / "2026" / "recompute_queue.txt"
lock_path = FACTOR_DIR / "2026" / "recompute.lock"

con = duckdb.connect()
dates = [r[0] for r in con.execute(
    "SELECT DISTINCT date::VARCHAR FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet' "
    "WHERE date >= '2026-01-06' AND date <= '2026-04-30' ORDER BY date"
).fetchall()]
con.close()
print(f"Dates: {len(dates)}")

from analysis_v2.factor_compute.runner import _get_symbols_with_data
syms = [s["symbol"] for s in _get_symbols_with_data("data_cache/market_data", min_days=60)]
print(f"Symbols: {len(syms)}")
print(f"Batch factors: {len(_BATCH_COMPUTABLE_FACTORS)}")

store = FactorStore(FACTOR_DIR)
t0 = time.time()

for i, date in enumerate(dates):
    date_t0 = time.time()
    existing_path = FACTOR_DIR / date[:4] / date / "factors.parquet"
    if not existing_path.exists():
        print(f"[{i+1}/{len(dates)}] {date}: no file, skip")
        continue
    
    # Check if batch factors are already valid
    existing = pd.read_parquet(existing_path, columns=[c for c in _BATCH_COMPUTABLE_FACTORS if c != "boll"] + ["symbol"])
    need_update = False
    for c in _BATCH_COMPUTABLE_FACTORS:
        if c in existing.columns and existing[c].isna().mean() > 0.5:
            need_update = True
            break
    if not need_update:
        print(f"[{i+1}/{len(dates)}] {date}: already OK, skip")
        continue

    init_data_source("data_cache/market_data")
    base_ds = DataSourceContext.get_data_source()
    session = SessionDataSource(base_ds, syms, end_date=date)
    DataSourceContext.set_data_source(session)
    try:
        computer = FactorComputer(factor_names=list(_BATCH_COMPUTABLE_FACTORS))
        result = computer.compute(date, syms)
        if result.df.empty:
            print(f"[{i+1}/{len(dates)}] {date}: empty result")
            continue
        
        meta = {"factor_count": len([c for c in result.df.columns if c not in ("date","symbol")]),
                "note": "batch_recompute"}
        merged, _ = store.merge_and_write(date, result.df, meta=meta, force=False,
                                           on=["date", "symbol"], preserve_old=["date", "symbol"])
        elapsed = time.time() - date_t0
        batch_ok = sum(1 for c in _BATCH_COMPUTABLE_FACTORS if c in merged.columns and merged[c].isna().mean() < 0.5)
        print(f"[{i+1}/{len(dates)}] {date}: merged={len(merged)} rows, {batch_ok}/{len(_BATCH_COMPUTABLE_FACTORS)} batch OK, {elapsed:.0f}s")
    except Exception as e:
        print(f"[{i+1}/{len(dates)}] {date}: ERROR - {e}")
    finally:
        DataSourceContext.set_data_source(base_ds)

total = time.time() - t0
print(f"\nDone: {len(dates)} dates in {total:.0f}s ({total/60:.1f}min)")
