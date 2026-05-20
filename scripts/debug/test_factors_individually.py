#!/usr/bin/env python3
"""Test individual factors one by one to find which one hangs."""
import os, sys, time, logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

logging.basicConfig(level=logging.WARNING, format="%(message)s")

from analysis_v2.factors import FactorRegistry
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.storage import StorageDataSource

SYMBOLS = ["000001.SZ", "000002.SZ", "000333.SZ", "600519.SH", "600036.SH"]
DATE = "2026-05-15"

base_ds = StorageDataSource()
session_ds = SessionDataSource(base_ds, SYMBOLS, DATE)
DataSourceContext.set_data_source(session_ds)

from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE

# test non-batch categories (individual path)
BATCH_CATS = {"technical", "momentum", "volatility", "return_derived", "talib", "gs_quant"}
EXCLUDE_CATS = {"intraday", "ai_gen", "champion", "expression", "custom", "qlib", "alpha101", "alpha191", "northbound"}

all_factors = FactorRegistry.list_factors()
tested = set()

for name in sorted(all_factors):
    try:
        f = FactorRegistry.get(name)
    except API_EXCEPTIONS:
        continue
    if not f.category or f.category in BATCH_CATS or f.category in EXCLUDE_CATS:
        continue
    if name in tested:
        continue
    tested.add(name)

    t0 = time.time()
    try:
        df = FactorRegistry.compute_batch(name, SYMBOLS, end_date=DATE, serial=True)
        elapsed = time.time() - t0
        if df is not None and not df.empty:
            print(f"OK {elapsed:5.1f}s {name:<40} shape={str(df.shape):<12} [{f.category}]")
        else:
            print(f"EM {elapsed:5.1f}s {name:<40} [{f.category}]")
    except API_EXCEPTIONS as e:
        print(f"ER {time.time()-t0:5.1f}s {name:<40} {str(e)[:80]} [{f.category}]")

print(f"\nTested {len(tested)} individual factors")
