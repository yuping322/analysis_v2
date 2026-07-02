#!/usr/bin/env python3
"""
8-Dimension Alpha Evaluation — CLI entry point.

Usage:
    uv run python scripts/eight_dim_eval.py
    uv run python scripts/eight_dim_eval.py --cache-dir data_cache --start-date 2026-01-01 --end-date 2026-06-30

This will:
1. Load market data + build all factor panels
2. Compute 8-dimension composites
3. Evaluate IC/IR per dimension
4. Cross-regime evaluation (Bull 24Q1, Crash 25Jan, Bear 26May)
5. Orthogonality matrix
6. Print full report
"""

import logging
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    stream=sys.stdout,
)

from analysis_v2.evaluation.statistics.evaluate_defense_alpha_theme import evaluate_new_factors
from analysis_v2.evaluation.statistics.eight_dimensions import (
    add_eight_dim_composites,
    evaluate_eight_dimensions,
    EIGHT_DIMENSIONS,
)
from analysis_v2.evaluation.statistics.fast_batch_evaluator import load_raw_data


def main():
    import argparse

    parser = argparse.ArgumentParser(description="8-Dimension Alpha Evaluation")
    parser.add_argument("--cache-dir", default="data_cache", help="Cache directory")
    parser.add_argument("--start-date", default="2026-01-01", help="Start date")
    parser.add_argument("--end-date", default="2026-06-30", help="End date")
    parser.add_argument("--warmup-days", type=int, default=120, help="Warmup days")
    parser.add_argument("--min-stocks", type=int, default=30, help="Min stocks")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    args = parser.parse_args()

    # Run full pipeline via evaluate_new_factors (includes 8D eval now)
    logger = logging.getLogger("eight_dim_eval")
    logger.info("=" * 60)
    logger.info("8-Dimension Alpha Evaluation Pipeline")
    logger.info("=" * 60)
    logger.info(f"Period: {args.start_date} → {args.end_date}")
    logger.info(f"Cache: {args.cache_dir}")
    logger.info(f"Warmup: {args.warmup_days}d")

    # This will trigger the full pipeline including 8D composites
    result = evaluate_new_factors(
        cache_dir=args.cache_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        warmup_days=args.warmup_days,
        min_stocks=args.min_stocks,
        output_dir=args.output_dir,
    )

    logger.info("Pipeline complete.")
    return result


if __name__ == "__main__":
    main()
