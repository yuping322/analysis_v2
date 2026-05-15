#!/usr/bin/env python
"""
Pinpoint exactly what's slow in compute_batch for 10 symbols.
"""
import logging
import time

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s", force=True)

import analysis_v2.factors.guosheng  # noqa: F401
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.symbols import get_commercial_symbols
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factors.base import FactorRegistry

DATE = "2026-05-13"
all_syms = get_commercial_symbols()
SYMBOLS = all_syms[:10]
print(f"Symbols: {SYMBOLS}")

base_ds = init_data_source(str(CACHE_DIR / "market_data"))

t0 = time.time()
session = SessionDataSource(base_ds, SYMBOLS, end_date=DATE)
DataSourceContext.set_data_source(session)
print(f"Session preload: {time.time()-t0:.2f}s")

# Check cache keys
for table in ["financial_balance", "financial_income", "financial_cashflow"]:
    keys = list(session._raw_cache.get(table, {}).keys())
    print(f"  {table}: {keys}")

# Verify cache hit for ALL symbols
print("\n=== Verify cache hits ===")
for sym in SYMBOLS:
    for table in ["balance", "income", "cashflow"]:
        t0 = time.time()
        df = session.get_financial(sym, table=table, period="quarterly")
        elapsed = time.time() - t0
        status = "HIT" if elapsed < 0.01 else f"MISS({elapsed:.3f}s)"
        print(f"  get_financial({sym}, {table}): {status}")

# Now time compute()
print("\n=== Timing compute() per symbol ===")
factor = FactorRegistry.get("current_ratio")
total = 0
for sym in SYMBOLS:
    t0 = time.time()
    result = factor.compute(sym, end_date=DATE)
    elapsed = time.time() - t0
    total += elapsed
    print(f"  compute({sym}): {elapsed:.4f}s, len={len(result) if result is not None else 0}")
print(f"  TOTAL serial: {total:.2f}s")

# Now time compute_batch
print("\n=== Timing compute_batch ===")
t0 = time.time()
df = factor.compute_batch(SYMBOLS, end_date=DATE)
elapsed = time.time() - t0
print(f"  compute_batch: {elapsed:.2f}s")
