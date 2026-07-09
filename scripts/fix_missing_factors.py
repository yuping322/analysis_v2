"""
Compute and cache 7 missing strategy factors into the correct parquet format.

This script uses the correct write path (factors_{category}.parquet) that
FactorCache can read. It runs all 3 jk2bt factors in serial mode.

For financial/momentum factors, use factor_batch CLI:
  analysis-v2 factor factor-batch --categories financial --start-date 2023-06-01 --end-date 2025-12-31
  analysis-v2 factor factor-batch --categories momentum --start-date 2023-06-01 --end-date 2025-12-31

Usage:
    uv run python3 scripts/fix_missing_factors.py
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("fix_missing")

import analysis_v2.factors.production
import analysis_v2.factors.jk2bt
import analysis_v2.factors.etf_alpha_layer
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.core import FactorCache
from analysis_v2.core.config import FACTOR_CACHE_DIR

START, END = "2024-01-01", "2025-12-31"

# Category mappings for correct write path
CATEGORY_MAP = {
    "team_coin_cond_mom": "momentum",
    "cpv_pv_corr": "price_volume",
    "cgo_capital_gain_overhang": "behavioral",
}


def write_factor_parquet(factor_name: str, panel: pd.DataFrame, category: str) -> int:
    """Write factor data to factors_{category}.parquet in date-partitioned dir."""
    if panel is None or panel.empty:
        return 0
    
    factor_dir = Path(FACTOR_CACHE_DIR)
    n = 0
    
    for date, row in panel.iterrows():
        dt = pd.Timestamp(date)
        ds = dt.strftime("%Y-%m-%d")
        yr = str(dt.year)
        
        valid = row.dropna()
        if len(valid) < 5:
            continue
        
        # Build data frame with symbol + factor column (no date column needed)
        df = pd.DataFrame({factor_name: valid.values}, index=valid.index)
        df.index.name = "symbol"
        df = df.reset_index()
        
        # Write to factors_{category}.parquet
        day_dir = factor_dir / yr / ds
        day_dir.mkdir(parents=True, exist_ok=True)
        fp = day_dir / f"factors_{category}.parquet"
        
        if fp.exists():
            existing = pd.read_parquet(fp)
            if factor_name not in existing.columns:
                existing = existing.merge(df, on="symbol", how="left")
                existing.to_parquet(fp, index=False)
            # else already exists, skip
        else:
            df.to_parquet(fp, index=False)
        n += 1
    
    return n


def verify(fname: str) -> tuple[bool, str]:
    try:
        panel = FactorCache().get(fname, START, END)
        if panel is not None and not panel.empty:
            return True, f"{panel.shape[0]}×{panel.shape[1]}"
    except Exception:
        pass
    return False, "empty"


def compute_and_write(fname: str, symbols: list[str]) -> bool:
    """Compute factor and write to correct parquet location."""
    factor_cls = FactorRegistry.get(fname)
    if factor_cls is None:
        logger.error("  %s not in registry", fname)
        return False
    
    category = CATEGORY_MAP.get(fname, "factors")
    t0 = time.time()
    
    panel = factor_cls.compute_batch(
        symbols=symbols, start_date=START, end_date=END, serial=False
    )
    
    if panel is None or panel.empty:
        logger.warning("  Empty panel for %s", fname)
        return False
    
    n = write_factor_parquet(fname, panel, category)
    if n > 0:
        logger.info("  ✅ %s: %d dates, %.0fs", fname, n, time.time() - t0)
        return True
    else:
        logger.warning("  ⚠️  %s: %d/%d dates written", fname, n, len(panel))
        return False


def main():
    # Get symbols from market panel
    ohlcv = FactorCache().load_market_panel("2024-01-15", "2024-01-31")
    close = ohlcv.get("close")
    if close is None:
        logger.error("No close data")
        return 1
    symbols = list(close.columns[:1000])
    logger.info("Using %d symbols", len(symbols))
    
    # Compute and write jk2bt factors
    all_ok = True
    for fname in ["team_coin_cond_mom", "cpv_pv_corr", "cgo_capital_gain_overhang"]:
        ok, desc = verify(fname)
        if ok:
            logger.info("✅ %s already cached: %s", fname, desc)
            continue
        
        logger.info("\nComputing %s...", fname)
        all_ok &= compute_and_write(fname, symbols)
    
    # Print summary
    logger.info("\n=== Summary ===")
    logger.info("jk2bt factors (direct compute):")
    for f in ["team_coin_cond_mom", "cpv_pv_corr", "cgo_capital_gain_overhang"]:
        ok, desc = verify(f)
        logger.info("  %s %s: %s", "✅" if ok else "⚠️", f, desc)
    
    logger.info("\nfinancial/momentum factors (need factor_batch):")
    logger.info("  1. analysis-v2 factor factor-batch --categories financial --start-date 2023-06-01 --end-date 2025-12-31")
    logger.info("  2. analysis-v2 factor factor-batch --categories momentum --start-date 2023-06-01 --end-date 2025-12-31")
    logger.info("  (covers: F_SCORE, cfp, TATA, etf_r2_momentum)")
    
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
