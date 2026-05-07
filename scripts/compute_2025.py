"""快速计算 2025 年全部因子"""
import logging, time, duckdb, pandas as pd
logging.basicConfig(level=logging.WARNING)
logging.getLogger('duckdb').setLevel(logging.ERROR)

from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.runner import compute_factors
from analysis_v2.factor_compute.config import ALL_FACTORS
FACTORS = [f for f in ALL_FACTORS if not f.startswith('alpha')]
print(f'Skip alpha101/191: {len(ALL_FACTORS)} -> {len(FACTORS)} factors')

init_data_source('data_cache/market_data')

c1 = duckdb.connect()
dates = [r[0] for r in c1.execute(
    "SELECT DISTINCT date::VARCHAR FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet' "
    "WHERE date >= '2025-01-01' AND date <= '2025-12-31' ORDER BY date"
).fetchall()]
c1.close()

c2 = duckdb.connect()
symbols = [r[0] for r in c2.execute(
    "SELECT DISTINCT symbol FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet' "
    "WHERE date >= '2025-01-01' GROUP BY symbol ORDER BY symbol LIMIT 500"
).fetchall()]
c2.close()

print(f'Dates: {len(dates)}, Symbols: {len(symbols)}, Factors: {len(ALL_FACTORS)}', flush=True)
t_start = time.time()

for i, d in enumerate(dates):
    t0 = time.time()
    try:
        result = compute_factors(d, symbols, force=False)
        t1 = time.time()
        fc = result.get('meta', {}).get('factor_count', '?')
        sc = result.get('meta', {}).get('symbol_count', '?')
        print(f'[{i+1}/{len(dates)}] {d} OK 因子={fc} 股票={sc} {t1-t0:.0f}s', flush=True)
    except Exception as e:
        print(f'[{i+1}/{len(dates)}] {d} ERR {e}', flush=True)

print(f'Done in {(time.time()-t_start)/60:.1f} min', flush=True)
