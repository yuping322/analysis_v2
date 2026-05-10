"""
Compute ALL factors for the first week of March 2025.
Strategy: 913 stocks split into batches (~200/batch), reuse SessionDataSource per batch,
process one date at a time with retries.
"""
import os, sys, time, gc
os.environ['TQDM_DISABLE'] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analysis_v2.core.logging_config import setup_logging
from analysis_v2.core.compute_tracker import ComputeTracker

log_dir = f"logs/runs/mar2025_w1_{time.strftime('%Y%m%d_%H%M%S')}"
logger = setup_logging(log_dir=log_dir)

import duckdb
import pyarrow.parquet as pq
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.runner import get_commercial_symbols
from analysis_v2.factor_compute.computer import FactorComputer
from analysis_v2.factor_compute.raw_formatter import format_raw_data
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.core.cache import FactorStore
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.core.config import FACTOR_CACHE_DIR

DATES = ["2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06", "2025-03-07"]
BATCH_SIZE = 200

con = duckdb.connect()
available_dates = set(r[0] for r in con.execute(
    "SELECT DISTINCT date::VARCHAR FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet' "
    "WHERE date >= '2025-03-03' AND date <= '2025-03-07' ORDER BY date"
).fetchall())
con.close()
print(f"Trading days available: {sorted(available_dates)}")

dates = [d for d in DATES if d in available_dates]
print(f"Dates to process: {dates}")

all_syms = get_commercial_symbols()
sym_batches = [all_syms[i:i+BATCH_SIZE] for i in range(0, len(all_syms), BATCH_SIZE)]
logger.info("Trading days available: %s", sorted(available_dates))
logger.info("Dates to process: %d", len(dates))
logger.info("Symbols: %d, Batches: %d (%d/batch)", len(all_syms), len(sym_batches), BATCH_SIZE)

# Filter factors - exclude alpha/ai/qlib (too slow)
all_factors = FactorRegistry.list_factors()
all_factors = [f for f in all_factors
               if not f.startswith('alpha') and not f.startswith('ai_') and not f.startswith('qlib_alpha')]
logger.info("Factors: %d", len(all_factors))

base_ds = init_data_source("data_cache/market_data")
store = FactorStore(FACTOR_CACHE_DIR)

tracker = ComputeTracker(logger).start(len(dates))

for bi, syms in enumerate(sym_batches):
    tracker.batch_start(bi + 1, len(sym_batches), len(syms))
    gc.collect()
    # Use the LAST date as end_date so SessionDataSource covers the full range
    session = SessionDataSource(base_ds, syms, end_date=dates[-1])
    DataSourceContext.set_data_source(session)
    logger.info("  Session ready: %.0fs", time.time() - tracker._batch_start)

    for i, date in enumerate(dates):
        tracker.date_start(date, i + 1)
        retries = 0
        max_retries = 2
        while retries < max_retries:
            try:
                computer = FactorComputer(factor_names=all_factors)
                result = computer.compute(date, syms)
                if result.df.empty:
                    tracker.date_skip(date, "EMPTY")
                    break

                raw_df = format_raw_data(date, syms)
                combined = result.df.merge(raw_df, on=["date","symbol"], how="left") if not raw_df.empty else result.df

                merged, _ = store.merge_and_write(date, combined, force=False,
                    on=["date","symbol"], preserve_old=["date","symbol"])

                n_factor = len([c for c in merged.columns if c not in ("date","symbol") and not c.startswith("raw_")])
                n_err = len(result.errors)
                tracker.date_done(date, factors=n_factor, rows=len(merged), errors=n_err)
                break
            except Exception as e:
                retries += 1
                elapsed = time.time() - tracker._date_start
                if retries >= max_retries:
                    tracker.date_fail(date, f"{e} ({elapsed:.0f}s)")
                else:
                    logger.warning("[%d/%d] %s: attempt %d/%d failed (%s): %s",
                                   i + 1, len(dates), date, retries, max_retries,
                                   elapsed, e)
                    gc.collect()

    DataSourceContext.set_data_source(base_ds)
    tracker.batch_done()

tracker.done()
tracker.flush(f"{log_dir}/metrics.jsonl")
