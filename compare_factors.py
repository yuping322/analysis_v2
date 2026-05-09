#!/usr/bin/env python3
"""
Wrapper: compare own factors vs commercial (BigQuant) data.
Merged into analysis_v2.factor_compute.validation.compare_factors.run_factor_comparison
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_v2.factor_compute.validation.compare_factors import run_factor_comparison

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Compare A/B factor data")
    p.add_argument("--all", action="store_true", help="Compare ALL common dates")
    p.add_argument("--dates", type=str, default=None, help="Comma-separated dates")
    p.add_argument("--output", type=str, default=None, help="CSV output path")
    args = p.parse_args()
    dates = [d.strip() for d in args.dates.split(",")] if args.dates else None
    result = run_factor_comparison(dates=dates, output_path=args.output, verbose=True)
    if result.empty:
        print("No results")
        sys.exit(1)
