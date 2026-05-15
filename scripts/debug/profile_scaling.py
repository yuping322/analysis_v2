#!/usr/bin/env python
"""
Test scaling: 10 stocks × 10 factors to understand per-factor overhead
with warm SessionDataSource cache.
"""
import logging
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("perf")

import analysis_v2.factors.guosheng  # noqa: F401

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.symbols import get_commercial_symbols
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factors.base import FactorRegistry

DATE = "2026-05-13"

# Use first 10 symbols
all_syms = get_commercial_symbols()
SYMBOLS = all_syms[:10]
logger.info("Testing with %d symbols: %s", len(SYMBOLS), SYMBOLS)

# Pick representative factors from different sub-categories
TEST_FACTORS = [
    # balance sheet
    "current_ratio", "debt_asset_ratio", "bps",
    # income statement
    "roe", "roa", "grossmargin_ratio",
    # growth (YoY, uses _ttm + _calc_yoy_growth)
    "yoy_eps", "yoy_bps",
    # cash flow
    "ocfp",
    # market
    "ep",
]


def main():
    # Init
    t0 = time.time()
    base_ds = init_data_source(str(CACHE_DIR / "market_data"))
    logger.info("base_ds init: %.2fs", time.time() - t0)

    # Preload SessionDataSource
    t0 = time.time()
    session = SessionDataSource(base_ds, SYMBOLS, end_date=DATE)
    DataSourceContext.set_data_source(session)
    preload_time = time.time() - t0
    logger.info("SessionDataSource preload: %.2fs", preload_time)

    # Compute each factor
    timings = {}
    for fi, name in enumerate(TEST_FACTORS):
        t0 = time.time()
        factor = FactorRegistry.get(name)
        df = factor.compute_batch(SYMBOLS, end_date=DATE)
        elapsed = time.time() - t0
        n_valid = 0
        if df is not None and not df.empty:
            n_valid = df.iloc[-1].notna().sum()
        timings[name] = {"elapsed": elapsed, "valid": n_valid}
        logger.info("[%d/%d] %s: %.2fs, valid=%d/%d",
                     fi+1, len(TEST_FACTORS), name, elapsed, n_valid, len(SYMBOLS))

    # Summary
    logger.info("\n" + "="*60)
    logger.info("SUMMARY: %d symbols, %d factors", len(SYMBOLS), len(TEST_FACTORS))
    logger.info("Preload time: %.2fs", preload_time)
    total_compute = sum(t["elapsed"] for t in timings.values())
    avg = total_compute / len(timings)
    logger.info("Total compute: %.2fs, avg: %.2fs/factor", total_compute, avg)
    logger.info("Total (preload+compute): %.2fs", preload_time + total_compute)
    logger.info("\nPer-factor breakdown:")
    for name, t in sorted(timings.items(), key=lambda x: -x[1]["elapsed"]):
        logger.info("  %-25s %6.2fs  valid=%d/%d", name, t["elapsed"], t["valid"], len(SYMBOLS))

    # Estimate for 913 stocks
    scale = len(all_syms) / len(SYMBOLS)
    logger.info("\n" + "="*60)
    logger.info("ESTIMATE for %d stocks:", len(all_syms))
    logger.info("  Total compute: %.0fs (%.1f min)", total_compute * scale, total_compute * scale / 60)
    logger.info("  + preload ~30s")
    logger.info("  Grand total: ~%.0fs (%.1f min)", total_compute * scale + 30, (total_compute * scale + 30) / 60)


if __name__ == "__main__":
    main()
