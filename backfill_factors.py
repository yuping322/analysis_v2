#!/usr/bin/env python3
"""
Wrapper: sequential factor backfill.
Merged into analysis_v2.factor_compute.backfill.run_sequential_backfill
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_v2.factor_compute.backfill import run_sequential_backfill

if __name__ == "__main__":
    result = run_sequential_backfill()
    print(f"Done: {result['processed']} processed, {result['skipped']} skipped, {result['failed']} failed in {result['total_time']:.0f}s")
