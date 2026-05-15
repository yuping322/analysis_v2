#!/usr/bin/env python
"""
Profile guosheng factor performance — break down where time is spent.
Tests with very small batch (3 stocks, 2 factors) to understand bottleneck.
"""
import logging
import time
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("perf")

# Minimal test
SYMBOLS = ["000001.SZ", "600000.SH", "000002.SZ"]  # 3 stocks
DATE = "2026-05-13"
FACTORS = ["current_ratio", "roe"]  # 1 balance-sheet, 1 income-statement


def main():
    from analysis_v2.core.config import CACHE_DIR
    from analysis_v2.core.symbols import get_commercial_symbols
    from analysis_v2.data.session_cache import SessionDataSource
    from analysis_v2.data.abstract_data_source import DataSourceContext
    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.factors.base import FactorRegistry
    import analysis_v2.factors.guosheng  # register

    # 1. Time data source init
    t0 = time.time()
    base_ds = init_data_source(str(CACHE_DIR / "market_data"))
    logger.info("base_ds init: %.2fs", time.time() - t0)

    # 2. Time SessionDataSource init (preload + normalize)
    t0 = time.time()
    session = SessionDataSource(base_ds, SYMBOLS, end_date=DATE)
    DataSourceContext.set_data_source(session)
    logger.info("SessionDataSource init (preload): %.2fs", time.time() - t0)

    # 3. Time individual factors (warm cache)
    for fi, name in enumerate(FACTORS):
        t0 = time.time()
        factor = FactorRegistry.get(name)
        df = factor.compute_batch(SYMBOLS, end_date=DATE)
        elapsed = time.time() - t0
        shape = df.shape if df is not None else "None"
        logger.info("Factor %s: %.2fs, shape=%s", name, elapsed, shape)

    # 4. Time get_financial() calls directly
    from analysis_v2.data.abstract_data_source import DataSourceContext
    ds = DataSourceContext.get_data_source()

    # First call per table (cold for this symbol)
    for sym in SYMBOLS:
        for table in ["balance", "income", "cashflow"]:
            t0 = time.time()
            df = ds.get_financial(sym, table=table, period="quarterly")
            elapsed = time.time() - t0
            logger.info("get_financial(%s, %s): %.3fs, rows=%d", sym, table, elapsed, len(df) if df is not None else 0)

    # Repeated call (should be cached)
    for sym in SYMBOLS:
        for table in ["balance", "income", "cashflow"]:
            t0 = time.time()
            df = ds.get_financial(sym, table=table, period="quarterly")
            elapsed = time.time() - t0
            logger.info("REPEAT get_financial(%s, %s): %.3fs, rows=%d", sym, table, elapsed, len(df) if df is not None else 0)


if __name__ == "__main__":
    main()
