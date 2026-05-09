#!/usr/bin/env python3
"""
Wrapper: factor cleaning verification.
Merged into analysis_v2.data_quality.verify.run_factor_cleaning_verification
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_v2.data_quality.verify import run_factor_cleaning_verification

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--date", default="2026-04-29")
    p.add_argument("--no-clean", action="store_true", help="Skip commercial data cleaning")
    args = p.parse_args()
    result = run_factor_cleaning_verification(date=args.date, clean=not args.no_clean)
    print(f"Date: {result['date']}, Factors: {result['n_factors']}, "
          f"PASS: {result['summary']['n_pass']}, FAIL: {result['summary']['n_fail']}")
