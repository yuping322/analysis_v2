"""
最近 3 个月全量因子补算脚本
策略: 913 只分 5 批（~200/批），每批复用 SessionDataSource，逐日期计算全量因子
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
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.runner import get_commercial_symbols
from analysis_v2.factor_compute.computer import FactorComputer
from analysis_v2.factor_compute.config import POSTPROCESS
from analysis_v2.factor_compute.raw_formatter import format_raw_data
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.core.cache import FactorStore
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.core.config import FACTOR_CACHE_DIR

START, END = "2026-02-08", "2026-05-08"
BATCH_SIZE = 200  # 每批股票数

# 1. 交易日
con = duckdb.connect()
dates = [r[0] for r in con.execute(
    "SELECT DISTINCT date::VARCHAR FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet' "
    "WHERE date >= '2026-02-08' AND date <= '2026-05-08' ORDER BY date"
).fetchall()]
con.close()
print(f"Trading days: {len(dates)}")

# 2. 股票分批
all_syms = get_commercial_symbols()
sym_batches = [all_syms[i:i+BATCH_SIZE] for i in range(0, len(all_syms), BATCH_SIZE)]
print(f"Symbols: {len(all_syms)}, Batches: {len(sym_batches)} ({BATCH_SIZE}/batch)")

# 3. 过滤已完成日期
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
print(f"Dates to process: {len(todo)}")

# 4. 全量因子列表
from analysis_v2.factor_compute.computer import _BATCH_COMPUTABLE_FACTORS
all_factors = FactorRegistry.list_factors()
all_factors = [f for f in all_factors if not f.startswith('alpha') and not f.startswith('ai_') and not f.startswith('qlib_alpha')]
print(f"Factors: {len(all_factors)}")

# 5. 初始化数据源
base_ds = init_data_source("data_cache/market_data")

# 6. 分批处理
store = FactorStore(FACTOR_CACHE_DIR)
t_all = time.time()

for bi, syms in enumerate(sym_batches):
    batch_t0 = time.time()
    print(f"\n=== Batch {bi+1}/{len(sym_batches)}: {len(syms)} symbols ===")

    gc.collect()
    session = SessionDataSource(base_ds, syms, end_date=END)
    DataSourceContext.set_data_source(session)
    print(f"  Session ready: {time.time()-batch_t0:.0f}s")

    for i, date in enumerate(todo):
        date_t0 = time.time()
        try:
            computer = FactorComputer(factor_names=all_factors, postprocess=POSTPROCESS)
            result = computer.compute(date, syms)
            if result.df.empty:
                print(f"[b{bi+1}][{i+1}/{len(todo)}] {date}: EMPTY ({time.time()-date_t0:.0f}s)")
                continue

            raw_df = format_raw_data(date, syms)
            combined = result.df.merge(raw_df, on=["date","symbol"], how="left") if not raw_df.empty else result.df

            merged, _ = store.merge_and_write(date, combined, force=False,
                on=["date","symbol"], preserve_old=["date","symbol"])

            elapsed = time.time() - date_t0
            n_factor = len([c for c in merged.columns if c not in ("date","symbol") and not c.startswith("raw_")])
            n_raw = len([c for c in merged.columns if c.startswith("raw_")])
            n_err = len(result.errors)
            print(f"[b{bi+1}][{i+1}/{len(todo)}] {date}: {len(merged)}rows, {n_factor}factors, {n_raw}raw, {n_err}err, {elapsed:.0f}s")

        except Exception as e:
            elapsed = time.time() - date_t0
            print(f"[b{bi+1}][{i+1}/{len(todo)}] {date}: ERROR {e} ({elapsed:.0f}s)")
            import traceback; traceback.print_exc()

        if (i+1) % 10 == 0:
            pct = (i+1)/len(todo)*100
            eta = (time.time()-batch_t0)/(i+1)*(len(todo)-i-1)
            print(f"  Batch progress: {i+1}/{len(todo)} ({pct:.0f}%) ETA: {eta:.0f}s")

    DataSourceContext.set_data_source(base_ds)
    batch_elapsed = time.time() - batch_t0
    print(f"  Batch {bi+1} done: {batch_elapsed:.0f}s ({batch_elapsed/60:.1f}min)")

total = time.time() - t_all
print(f"\nAll done: {len(todo)} dates × {len(sym_batches)} batches in {total:.0f}s ({total/60:.1f}min)")
