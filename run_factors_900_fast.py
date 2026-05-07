import sys, os, time, pandas as pd
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT))

_SYMBOLS_PATH = Path("data_cache/ml_data/factors/2024/factors_20240102.csv")
if not _SYMBOLS_PATH.exists():
    print(f"Error: symbols file not found: {_SYMBOLS_PATH.resolve()}", flush=True)
    sys.exit(1)

symbols = []
with open(_SYMBOLS_PATH) as f:
    next(f)
    for line in f:
        sym = line.split(",")[0].strip().replace(".XSHE", ".SZ").replace(".XSHG", ".SH")
        symbols.append(sym)
print(f"Symbols: {len(symbols)}", flush=True)

from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.storage import StorageDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.runner import _generate_date_range
from analysis_v2.factors.base import FactorRegistry as FR

dates = list(reversed(_generate_date_range("2024-01-02", "2026-04-30")))
print(f"Dates (newest first): {len(dates)}", flush=True)

all_individual = [f for f in FR.list_factors()
                  if FR.get(f).category not in {'technical','volume','momentum','volatility','return_derived'}]
# Skip categories that return empty
skip_cats = {'northbound', 'macro', 'analyst', 'industry'}
all_individual = [f for f in all_individual if FR.get(f).category not in skip_cats]
print(f"Individual factors: {len(all_individual)}", flush=True)

BASE_DIR = "data_cache/market_data"

total_ok = 0
total_skip = 0

for i, date in enumerate(dates):
    t0 = time.time()
    try:
        base = StorageDataSource()
        session = SessionDataSource(base, symbols, end_date=date)
        DataSourceContext.set_data_source(session)

        result = FR.compute_factors_batch(all_individual, symbols, end_date=date, count=250)
        elapsed = time.time() - t0
        
        ok = sum(1 for v in result.values() if hasattr(v,'__len__') and len(v) > 0)
        total_ok += 1
        print(f"[{i+1}/{len(dates)}] {date}: {ok}/{len(result)} factors in {elapsed:.0f}s", flush=True)
    except Exception as e:
        print(f"[{i+1}/{len(dates)}] {date}: ERROR - {e}", flush=True)

print(f"\nDone: {total_ok}/{len(dates)} dates", flush=True)
