#!/usr/bin/env python3
"""
Wrapper: vectorized financial factor computation.
Merged into analysis_v2.factor_compute.complete_financial.run_vectorized_financial
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_v2.factor_compute.complete_financial import run_vectorized_financial

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--date", type=str, default="2026-04-29", help="Date")
    p.add_argument("--all-dates", action="store_true", help="Process all dates")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    result = run_vectorized_financial(date=args.date, all_dates=args.all_dates, dry_run=args.dry_run)
    print(f"Done: {result['dates_processed']} dates, {result['symbols_with_data']} symbols, {result['total_factors']} factors")
