#!/usr/bin/env python3
"""
Strategy A — Daily stock picks (refactored).

Loads factors from cache via lib/common, builds composite scores,
and outputs the top-K picks per the selected strategy.

Usage:
  uv run python scripts/strategy_a/src/daily_picks.py
  uv run python scripts/strategy_a/src/daily_picks.py --date 2026-06-30
  uv run python scripts/strategy_a/src/daily_picks.py --top-k 10 --json
  uv run python scripts/strategy_a/src/daily_picks.py --strategy S16_QualityGrowth
  uv run python scripts/strategy_a/src/daily_picks.py --output picks.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings

warnings.warn(
    "scripts/strategy_a/src/daily_picks.py is deprecated. "
    "Use analysis_v2.ml.platform.components.strategy instead.",
    DeprecationWarning,
    stacklevel=2,
)
from pathlib import Path

warnings.filterwarnings("ignore")

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR.parent))
from lib.common import build_composite, load_factors_baseline
from src.strategy_definitions import ALL_STRATEGIES


def main() -> int:
    parser = argparse.ArgumentParser(description="Strategy A — Daily stock picks")
    parser.add_argument("--date", default=None, help="Target date (default: latest)")
    parser.add_argument("--strategy", default="S8_GrowthDefense", help="Strategy ID")
    parser.add_argument("--top-k", type=int, default=30, help="Number of picks")
    parser.add_argument("--output", default=None, help="Output CSV path")
    parser.add_argument("--json", action="store_true", help="JSON output")
    args = parser.parse_args()

    close, factors = load_factors_baseline()
    meta = ALL_STRATEGIES.get(args.strategy)
    if meta is None:
        print(
            f"Unknown strategy: {args.strategy}. Available: {sorted(ALL_STRATEGIES)}",
            file=sys.stderr,
        )
        return 1

    comp = build_composite(factors, dict(meta.weights), close)
    target = args.date or str(close.index[-1].date())
    if target not in comp.index:
        dates = comp.index[comp.index <= target]
        if len(dates) == 0:
            print(f"No data before {target}", file=sys.stderr)
            return 1
        target = str(dates[-1].date())

    row = comp.loc[target].dropna().sort_values(ascending=False)
    k = min(args.top_k, len(row))
    picks = row.head(k).reset_index()
    picks.columns = ["symbol", "score"]

    if args.json:
        records = picks.to_dict(orient="records")
        print(
            json.dumps(
                {
                    "date": target,
                    "strategy": args.strategy,
                    "top_k": args.top_k,
                    "picks": records,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"\n=== {args.strategy} Top-{args.top_k} picks for {target} ===\n")
        print(picks.to_string(index=False))

    if args.output:
        picks.to_csv(args.output, index=False)
        print(f"\nSaved to {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
