#!/usr/bin/env python3
"""
Wrapper: backfill missing financial factors.
Merged into analysis_v2.factor_compute.complete_financial.backfill_missing_financial
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_v2.factor_compute.complete_financial import backfill_missing_financial

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--date", type=str, help="Single date to process")
    p.add_argument("--dry-run", action="store_true", help="Preview only")
    args = p.parse_args()
    result = backfill_missing_financial(date_filter=args.date, dry_run=args.dry_run)
    print(f"Done: {result['ok']} ok, {result['skip']} skip, {result['fail']} fail")
