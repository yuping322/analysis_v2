#!/usr/bin/env python3
"""Compute all factors for Jan 2025, ~900 stocks, ~1000 factors."""
import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

from analysis_v2.factor_compute.recompute import run_recompute

if __name__ == '__main__':
    result = run_recompute(
        start_date='2025-01-02',
        end_date='2025-01-27',
        workers=4,
        force=True,
        max_symbols=900,
        skip_alpha=False,
    )
    print(f"\nDone: {result}")
