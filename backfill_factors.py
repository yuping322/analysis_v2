"""Direct sequential factor backfill - bypass recompute_factors.py"""
import os, time, warnings, logging, sys, glob as _glob
os.environ['TQDM_DISABLE'] = '1'
warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.WARNING, format='%(asctime)s [%(levelname)s] %(message)s')

from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.runner import get_commercial_symbols, _check_date_has_data, FACTOR_CACHE_DIR
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.computer import FactorComputer
from analysis_v2.factor_compute.config import POSTPROCESS
from analysis_v2.factor_compute.raw_formatter import format_raw_data
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.core.cache import FactorStore

import pyarrow.parquet as pq

base_ds = init_data_source('data_cache/market_data')
symbols = get_commercial_symbols()
core_f = [f for f in FactorRegistry.list_factors() if FactorRegistry.get(f).category != 'intraday']
print(f'{len(symbols)} syms, {len(core_f)} factors', flush=True)

con = __import__('duckdb').connect()
dates_raw = con.execute("SELECT DISTINCT date::VARCHAR FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet' WHERE date >= '2022-06-23' AND date <= '2026-05-04' ORDER BY date").fetchall()
con.close()
all_dates = [r[0] for r in dates_raw]
print(f'{len(all_dates)} total dates', flush=True)

store = FactorStore(FACTOR_CACHE_DIR)
todo = []
for d in all_dates:
    fp = FACTOR_CACHE_DIR / d[:4] / d / 'factors.parquet'
    if fp.exists():
        try:
            cols = set(pq.read_schema(str(fp)).names)
            existing = len([c for c in cols if c not in ('date','symbol')])
            if existing >= len(core_f): continue
        except: pass
    todo.append(d)

print(f'{len(todo)} dates to process (newest first)', flush=True)
todo.reverse()
# 预加载一次数据，所有日期复用同一个 SessionDataSource
print(f'Preloading SessionDataSource for {len(symbols)} symbols...', flush=True)
t0 = time.time()
session = SessionDataSource(base_ds, symbols, end_date='2026-05-04')
DataSourceContext.set_data_source(session)
print(f'Preloaded in {time.time()-t0:.0f}s', flush=True)

store = FactorStore(FACTOR_CACHE_DIR)
t_all = time.time()
n_skipped = 0
for idx, date in enumerate(todo):
    # 检查是否已有足够因子列
    fp = FACTOR_CACHE_DIR / date[:4] / date / 'factors.parquet'
    if fp.exists():
        try:
            cols = set(pq.read_schema(str(fp)).names)
            existing = len([c for c in cols if c not in ('date','symbol')])
            if existing >= len(core_f):
                n_skipped += 1
                continue
        except: pass

    t0 = time.time()
    try:
        computer = FactorComputer(factor_names=core_f, postprocess=POSTPROCESS)
        result = computer.compute(date, symbols)
        raw_df = format_raw_data(date, symbols)
        combined = result.df.merge(raw_df, on=['date','symbol'], how='left') if not raw_df.empty else result.df
        store.merge_and_write(date, combined, {'factor_count': len(combined.columns)-2})
        elapsed = time.time() - t0
        print(f'[{idx+1}/{len(todo)}] {date}: {elapsed:.0f}s {len(combined)}rows {len(combined.columns)-2}cols', flush=True)
    except Exception as e:
        elapsed = time.time() - t0
        logger = logging.getLogger(__name__)
        logger.warning('Backfill failed for %s: %s', date, e)
        print(f'[{idx+1}/{len(todo)}] {date}: FAILED {e}', flush=True)
    if (idx+1) % 10 == 0:
        remaining = (len(todo)-idx-1) * (time.time()-t_all)/(idx+1)
        print(f'  ETA: {remaining/60:.0f}min', flush=True)

print(f'DONE in {time.time()-t_all:.0f}s', flush=True)
