"""Compute all factors for Jan 2025, one date at a time (serial)."""
import sys, os, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logging.getLogger('analysis_v2').setLevel(logging.WARNING)
logging.getLogger('duckdb').setLevel(logging.ERROR)

import duckdb
import pandas as pd
import numpy as np

from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.runner import get_commercial_symbols
from analysis_v2.core.cache import FactorStore
from analysis_v2.factor_compute.computer import FactorComputer
from analysis_v2.factor_compute.config import POSTPROCESS
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext

t_start = time.time()

# Get Jan 2025 trading dates
con = duckdb.connect()
dates = [r[0] for r in con.execute(
    "SELECT DISTINCT date::VARCHAR FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet' "
    "WHERE date >= '2025-01-02' AND date <= '2025-01-27' ORDER BY date"
).fetchall()]
con.close()
print(f"Jan 2025 trading dates: {dates} ({len(dates)} days)")

# Get symbols (900 stocks)
all_syms = get_commercial_symbols()[:900]
print(f"Symbols: {len(all_syms)}")

# Get all factors (exclude intraday)
all_factors = []
for f in FactorRegistry.list_factors():
    try:
        inst = FactorRegistry.get(f)
        if inst and inst.category != "intraday":
            all_factors.append(f)
    except:
        continue
print(f"Factors: {len(all_factors)}")

store = FactorStore('data_cache/factors')

for i, date in enumerate(dates):
    date_t0 = time.time()
    print(f"\n[{i+1}/{len(dates)}] Computing {date}...")

    base_ds = init_data_source("data_cache/market_data")
    session = SessionDataSource(base_ds, all_syms, end_date=date)
    DataSourceContext.set_data_source(session)

    try:
        computer = FactorComputer(factor_names=all_factors, postprocess=POSTPROCESS)
        result = computer.compute(date, all_syms)
        df = result.df
    finally:
        DataSourceContext.set_data_source(base_ds)

    if df.empty:
        print(f"  ABORT: no results for {date}")
        continue

    elapsed = time.time() - date_t0
    n_factors = len([c for c in df.columns if c not in ('date','symbol')])
    print(f"  Computed: {len(df)} rows x {n_factors} factors ({elapsed:.0f}s)")

    # Write
    combined, path = store.merge_and_write(date, df, force=True,
        on=["date", "symbol"], preserve_old=["date", "symbol"],
        meta={"computed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "factor_count": n_factors})

    # Verify
    own = pd.read_parquet(path)
    total_c = len([c for c in own.columns if c not in ('date','symbol')])
    full_c = sum(own[c].notna().all() for c in own.columns if c not in ('date','symbol'))
    half_c = sum((own[c].notna().sum() > len(own)*0.5) for c in own.columns if c not in ('date','symbol'))
    empty_c = sum(own[c].notna().sum() == 0 for c in own.columns if c not in ('date','symbol'))
    print(f"  Written: {len(own)} rows, {total_c} factors, full={full_c} half={half_c} empty={empty_c}")

total = time.time() - t_start
print(f"\n{'='*60}")
print(f"COMPLETE: {len(dates)} dates in {total/60:.1f} min")
