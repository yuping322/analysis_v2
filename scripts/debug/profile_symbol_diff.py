#!/usr/bin/env python
"""
Profile current_ratio for specific symbols to understand the 600s bottleneck.
"""
import logging
import time

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s", force=True)

import analysis_v2.factors.guosheng  # noqa: F401
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factors.base import FactorRegistry

DATE = "2026-05-13"

# Compare fast symbols (from first test) vs slow symbols (from second test)
FAST = ["000001.SZ", "600000.SH", "000002.SZ"]
SLOW = ["002001.SZ", "002003.SZ", "002004.SZ"]

base_ds = init_data_source(str(CACHE_DIR / "market_data"))

def test_symbols(label, symbols):
    print(f"\n{'='*60}")
    print(f"Testing {label}: {symbols}")
    print("="*60)

    session = SessionDataSource(base_ds, symbols, end_date=DATE)
    DataSourceContext.set_data_source(session)

    # Check data
    for sym in symbols:
        bal = session.get_financial(sym, table="balance", period="quarterly")
        inc = session.get_financial(sym, table="income", period="quarterly")
        cf  = session.get_financial(sym, table="cashflow", period="quarterly")
        print(f"\n  {sym}:")
        print(f"    balance: {bal.shape if bal is not None else None}, cols={list(bal.columns) if bal is not None else None}")
        print(f"    income:  {inc.shape if inc is not None else None}")
        print(f"    cashflow: {cf.shape if cf is not None else None}")

    # Time compute_batch
    t0 = time.time()
    factor = FactorRegistry.get("current_ratio")
    df = factor.compute_batch(symbols, end_date=DATE)
    elapsed = time.time() - t0
    print(f"\n  current_ratio compute_batch: {elapsed:.2f}s")
    if df is not None:
        print(f"  result shape: {df.shape}")

    # Time compute() individually
    for sym in symbols:
        t0 = time.time()
        factor = FactorRegistry.get("current_ratio")
        result = factor.compute(sym, end_date=DATE)
        elapsed = time.time() - t0
        print(f"  compute({sym}): {elapsed:.3f}s, len={len(result) if result is not None else None}")


test_symbols("FAST", FAST)
test_symbols("SLOW", SLOW)
