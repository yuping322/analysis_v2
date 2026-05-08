"""
补算 individual 因子 + raw_data：跳过 batch 路径，大幅减少内存
因为残缺日期已有 batch 因子（181个），只需要补 individual ~307个 + raw_* 524列
每次按 300 只股票分批
"""
import os, sys, time, warnings, gc
os.environ['TQDM_DISABLE'] = '1'
warnings.filterwarnings('ignore')



sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S')
logging.getLogger('analysis_v2').setLevel(logging.WARNING)
logging.getLogger('duckdb').setLevel(logging.ERROR)

import duckdb, pyarrow.parquet as pq
from analysis_v2.factor_compute.runner import compute_factors, get_commercial_symbols
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.computer import FactorComputer
from analysis_v2.factor_compute.config import POSTPROCESS
from analysis_v2.factor_compute.raw_formatter import format_raw_data
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.core.cache import FactorStore
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.core.config import FACTOR_CACHE_DIR

START, END = "2026-02-08", "2026-05-08"
BATCH_SIZE = 300  # stocks per batch to cap memory

# 1. Trading days
con = duckdb.connect()
dates = [r[0] for r in con.execute(
    "SELECT DISTINCT date::VARCHAR FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet' "
    "WHERE date >= '2026-02-08' AND date <= '2026-05-08' ORDER BY date"
).fetchall()]
con.close()
print(f"Trading days: {len(dates)}")

# 2. Symbols
all_syms = get_commercial_symbols()
print(f"Symbols: {len(all_syms)}")

# 3. Get individual factors only (exclude batch-computable + raw_)
import analysis_v2.factors  # noqa: F401
from analysis_v2.factor_compute.computer import _BATCH_COMPUTABLE_FACTORS

all_factors = FactorRegistry.list_factors()
all_factors = [f for f in all_factors
               if not f.startswith('alpha') and not f.startswith('ai_') and not f.startswith('qlib_alpha')]
indiv_factors = [f for f in all_factors if f not in _BATCH_COMPUTABLE_FACTORS]
print(f"All factors: {len(all_factors)}, Individual: {len(indiv_factors)}")

# 4. Filter dates that need work (skip if already has raw_ columns)
todo = []
for d in dates:
    fp = f"data_cache/factors/{d[:4]}/{d}/factors.parquet"
    if os.path.exists(fp):
        try:
            cols = set(pq.read_schema(fp).names)
            has_raw = any(c.startswith('raw_') for c in cols)
            f_cols = len([c for c in cols if c not in ('date','symbol') and not c.startswith('raw_')])
            if has_raw and f_cols >= 600:
                continue
        except:
            pass
    todo.append(d)

print(f"\nDates to process: {len(todo)}")
for d in todo:
    print(f"  {d}")

# 5. Split symbols
sym_batches = [all_syms[i:i+BATCH_SIZE] for i in range(0, len(all_syms), BATCH_SIZE)]
print(f"Symbol batches: {len(sym_batches)} ({BATCH_SIZE}/batch)")

# 6. Init data source
base_ds = init_data_source("data_cache/market_data")
print("Data source ready")

# 7. Process each date
store = FactorStore(FACTOR_CACHE_DIR)
t_all = time.time()

for i, date in enumerate(todo):
    date_t0 = time.time()
    for bi, syms in enumerate(sym_batches):
        batch_t0 = time.time()
        try:
            # Compute only individual factors (skip batch path)
            base_ds = DataSourceContext.get_data_source()
            session = SessionDataSource(base_ds, syms, end_date=date)
            DataSourceContext.set_data_source(session)
            try:
                computer = FactorComputer(factor_names=indiv_factors, postprocess=POSTPROCESS)
                result = computer.compute(date, syms)

                if result.df.empty:
                    elapsed = time.time() - batch_t0
                    print(f"[{i+1}/{len(todo)}][b{bi+1}] {date}: empty result ({elapsed:.0f}s)")
                    continue

                # Format raw data
                raw_df = format_raw_data(date, syms)
                combined = result.df.merge(raw_df, on=["date", "symbol"], how="left") if not raw_df.empty else result.df

                # Merge into existing file (non-destructive)
                merged, _ = store.merge_and_write(
                    date, combined, force=False,
                    on=["date", "symbol"], preserve_old=["date", "symbol"],
                    meta={"factor_count": len(indiv_factors)}
                )
                elapsed = time.time() - batch_t0
                n_new = len([c for c in combined.columns if c not in ("date", "symbol")])
                print(f"[{i+1}/{len(todo)}][b{bi+1}] {date}: {len(syms)} stocks, {n_new} cols, {elapsed:.0f}s")
            finally:
                DataSourceContext.set_data_source(base_ds)
        except Exception as e:
            elapsed = time.time() - batch_t0
            print(f"[{i+1}/{len(todo)}][b{bi+1}] {date}: ERROR {e} ({elapsed:.0f}s)")

    elapsed = time.time() - date_t0
    print(f"  {date} done: {elapsed:.0f}s")

    if (i+1) % 5 == 0:
        pct = (i+1)/len(todo)*100
        eta = (time.time()-t_all)/(i+1)*(len(todo)-i-1)
        print(f"  Progress: {i+1}/{len(todo)} ({pct:.0f}%) ETA: {eta/60:.1f}min")

print(f"\nDone: {len(todo)} dates in {(time.time()-t_all)/60:.1f}min")
