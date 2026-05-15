#!/usr/bin/env python
"""
Check if SessionDataSource cache is being hit.
"""
import logging
import time

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s", force=True)

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.factor_compute.data import init_data_source

DATE = "2026-05-13"

# Test with both uppercase (from symbols.txt) and lowercase (from parquet)
SYMS_UPPER = ["002001.SZ", "002003.SZ"]
SYMS_LOWER = ["002001.sz", "002003.sz"]

base_ds = init_data_source(str(CACHE_DIR / "market_data"))

# Create session with UPPERCASE symbols
session = SessionDataSource(base_ds, SYMS_UPPER, end_date=DATE)
DataSourceContext.set_data_source(session)

# Check cache keys
print("=== Cache key check ===")
for table in ["financial_balance", "financial_income", "financial_cashflow"]:
    keys = list(session._raw_cache.get(table, {}).keys())
    print(f"{table} cache keys: {keys}")

# Try lookups with both cases
print("\n=== Lookup test ===")
for sym in SYMS_UPPER + SYMS_LOWER:
    for table in ["balance", "income", "cashflow"]:
        t0 = time.time()
        df = session.get_financial(sym, table=table, period="quarterly")
        elapsed = time.time() - t0
        hit = "CACHE HIT" if elapsed < 0.01 else "CACHE MISS (or slow hit)"
        print(f"  get_financial({sym:>12}, {table:>7}): {elapsed:.4f}s  {hit}  rows={len(df) if df is not None else 0}")
