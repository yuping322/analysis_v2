#!/usr/bin/env python3
"""
Strategy A — Paper trading tracker (refactored).

Tracks picks over time, compares with previous period,
and reports turnover / performance stats.

Usage:
  uv run python scripts/strategy_a/src/tracker.py
  uv run python scripts/strategy_a/src/tracker.py --date 2026-06-30
  uv run python scripts/strategy_a/src/tracker.py --strategy S16_QualityGrowth
  uv run python scripts/strategy_a/src/tracker.py --save /tmp/tracker
"""

from __future__ import annotations

import argparse
import sys
import warnings

warnings.warn(
    "scripts/strategy_a/src/tracker.py is deprecated. "
    "Use analysis_v2.ml.platform.components.strategy instead.",
    DeprecationWarning,
    stacklevel=2,
)
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR.parent))
from lib.common import build_composite, load_factors_baseline
from src.strategy_definitions import ALL_STRATEGIES

TRACKER_DIR = _SCRIPT_DIR.parent / "tracker_data"


def load_previous_picks(tracker_dir: Path, strategy: str) -> set[str] | None:
    """Load previous period's picks from saved CSV."""
    prev_file = tracker_dir / f"{strategy}_latest.csv"
    if not prev_file.exists():
        return None
    df = pd.read_csv(prev_file)
    if "symbol" in df.columns:
        return set(df["symbol"].dropna().tolist())
    return None


def save_current_picks(
    tracker_dir: Path, strategy: str, picks_df: pd.DataFrame, date: str
):
    """Save current picks to CSV with date prefix and as latest."""
    tracker_dir.mkdir(parents=True, exist_ok=True)
    # Save dated copy
    dated = tracker_dir / f"{strategy}_{date}.csv"
    picks_df.to_csv(dated, index=False)
    # Overwrite latest
    latest = tracker_dir / f"{strategy}_latest.csv"
    picks_df.to_csv(latest, index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Strategy A — Paper trading tracker")
    parser.add_argument("--date", default=None, help="Current date")
    parser.add_argument("--strategy", default="S8_GrowthDefense", help="Strategy ID")
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--save", default=None, help="Tracker data directory")
    parser.add_argument("--dry-run", action="store_true", help="Print only, no save")
    args = parser.parse_args()

    close, factors = load_factors_baseline()
    meta = ALL_STRATEGIES.get(args.strategy)
    if meta is None:
        available = sorted(ALL_STRATEGIES)
        print(
            f"Unknown strategy: {args.strategy}. Available: {available}",
            file=sys.stderr,
        )
        return 1

    tracker_dir = Path(args.save) if args.save else TRACKER_DIR
    target_date: str = args.date or str(close.index[-1].date())

    comp = build_composite(factors, dict(meta.weights), close)
    if target_date not in comp.index:
        dates = comp.index[comp.index <= target_date]
        if len(dates) == 0:
            print(f"No data before {target_date}", file=sys.stderr)
            return 1
        target_date = str(dates[-1].date())
    row = comp.loc[target_date].dropna().sort_values(ascending=False)
    k = min(args.top_k, len(row))
    picks = row.head(k).reset_index()
    picks.columns = ["symbol", "score"]

    prev_symbols = load_previous_picks(tracker_dir, args.strategy)
    current_symbols = set(picks["symbol"].tolist())
    new_entries = current_symbols - prev_symbols if prev_symbols else current_symbols
    removed = prev_symbols - current_symbols if prev_symbols else set()
    turnover = (
        (len(new_entries) + len(removed)) / (2 * len(current_symbols))
        if current_symbols
        else 0.0
    )

    print(f"\n=== {args.strategy} Tracker — {target_date} ===")
    print(f"  Top-{k} picks: {len(current_symbols)} stocks")
    if prev_symbols is not None:
        print(f"  Turnover vs last period: {turnover:.1%}")
        print(f"  New entries: {len(new_entries)}")
        print(f"  Removed: {len(removed)}")
    else:
        print("  (No previous picks — first run)")
    print(f"\nPicks (top {k}):")
    print(picks.to_string(index=False))

    if not args.dry_run:
        save_current_picks(tracker_dir, args.strategy, picks, target_date)
        print(f"\nSaved to {tracker_dir}/{args.strategy}_latest.csv")

    return 0


if __name__ == "__main__":
    sys.exit(main())
