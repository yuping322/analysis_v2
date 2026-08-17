#!/usr/bin/env python3
"""
Compute raw_daily_* lag factors for 2017-2023 + 2025.

Reads OHLCV from market panel, computes lag0-lag59 for 6 fields,
saves as factors_raw_daily.parquet in each date's factor cache directory.

Usage:
    uv run python3 scripts/compute_raw_daily_lags.py [--years 2017 2018 ...]
    uv run python3 scripts/compute_raw_daily_lags.py  # default: all missing years
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis_v2.core import FactorCache
from analysis_v2.core.config import FACTOR_CACHE_DIR

LOOKBACK = 60
FIELDS = ["close", "open", "high", "low", "volume", "amount"]
DRY_RUN = False


def process_year(year: int, lookback: int = LOOKBACK) -> int:
    factor_root = FACTOR_CACHE_DIR
    factor_year_dir = factor_root / str(year)
    if not factor_year_dir.exists():
        logging.warning("Factor cache dir %s not found", factor_year_dir)
        return 0

    lookback_start = f"{year - 1}-10-01"
    end = f"{year}-12-31"
    logging.info("Loading market panel %s → %s ...", lookback_start, end)
    t0 = time.time()
    cache = FactorCache()
    try:
        ohlcv = cache.load_market_panel(lookback_start, end)
    except Exception as e:
        logging.exception("Failed to load market panel: %s", e)
        return 0
    logging.info(
        "Loaded %d dates × %d symbols in %.1fs",
        len(ohlcv["close"]),
        len(ohlcv["close"].columns),
        time.time() - t0,
    )

    date_idx = ohlcv["close"].index
    all_symbols = ohlcv["close"].columns.tolist()
    n_symbols = len(all_symbols)
    date_positions = {d: i for i, d in enumerate(date_idx)}

    existing_dirs = set(d.name for d in factor_year_dir.iterdir() if d.is_dir())
    target_dates = sorted(
        d
        for d in date_idx
        if d.year == year and d.strftime("%Y-%m-%d") in existing_dirs
    )
    if not target_dates:
        logging.warning("No matching dates for %d", year)
        return 0

    logging.info("Processing %d dates for %d", len(target_dates), year)

    field_data = {}
    for field in FIELDS:
        if field not in ohlcv:
            continue
        field_data[field] = np.ascontiguousarray(ohlcv[field].values, dtype=np.float64)

    processed = 0
    for date in target_dates:
        date_str = date.strftime("%Y-%m-%d")
        out_dir = factor_year_dir / date_str
        out_path = out_dir / "factors_raw_daily.parquet"
        if out_path.exists():
            continue

        pos = date_positions.get(date)
        if pos is None:
            continue
        start_pos = max(0, pos - lookback + 1)

        row_data: dict = {"symbol": all_symbols, "date": date_str}
        for field in FIELDS:
            if field not in field_data:
                continue
            window = field_data[field][start_pos : pos + 1, :]
            n = window.shape[0]
            for lag in range(lookback):
                if n > lag:
                    row_data[f"raw_daily_{field}_lag{lag}"] = window[n - 1 - lag, :]
                else:
                    row_data[f"raw_daily_{field}_lag{lag}"] = np.full(n_symbols, np.nan)

        if DRY_RUN:
            processed += 1
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(row_data).to_parquet(out_path, index=False)

        processed += 1
        if processed % 20 == 0:
            logging.info("  [%d/%d] Saved %s", processed, len(target_dates), date_str)

    return processed


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    parser = argparse.ArgumentParser(description="Compute raw_daily_* lag factors")
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=[2017, 2018, 2019, 2020, 2021, 2022, 2023, 2025],
    )
    parser.add_argument("--lookback", type=int, default=LOOKBACK)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    global DRY_RUN
    DRY_RUN = args.dry_run

    total = 0
    for year in args.years:
        logging.info("=== Processing %d ===", year)
        t0 = time.time()
        n = process_year(year, lookback=args.lookback)
        elapsed = time.time() - t0
        logging.info(
            "=== %d done: %d dates in %.1fs (%.1f s/date) ===",
            year,
            n,
            elapsed,
            elapsed / max(n, 1),
        )
        total += n
    logging.info("=== All done: %d dates processed ===", total)


if __name__ == "__main__":
    main()
