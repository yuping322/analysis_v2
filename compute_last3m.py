#!/usr/bin/env python3
"""
Wrapper: batch backfill for recent 3 months.
Merged into analysis_v2.factor_compute.backfill.run_batch_backfill
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_v2.factor_compute.backfill import run_batch_backfill

if __name__ == "__main__":
    result = run_batch_backfill()
    print(f"Done: {result['dates']} dates x {result['batches']} batches in {result['total_time']:.0f}s")
