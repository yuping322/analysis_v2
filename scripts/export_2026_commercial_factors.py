#!/usr/bin/env python3
"""Export 2026 factor parquet → Commercial CSV format.

Converts our internal factor parquet files to the commercial CSV format used by
full_compare.py and dim_score_cache.py.

Input:
  data_cache/factors/2026/{date}/factors_*.parquet  (our internal format)
  data_cache/market_data/daily/stock_daily/date={date}/data.parquet  (OHLCV)

Output:
  data_cache/ml_data/factors/2026/factors_{YYYYMMDD}.csv

Transformations:
  - symbol: 000001.SZ → 000001.XSHE  (instrument column)
  - date → trade_date (YYYYMMDD integer)
  - column names: our internal → commercial source names (via reverse FactorMapping)
  - Append OHLCV columns (open, high, low, close, volume, amount)
  - Append derived columns: is_suspended, is_st, risk_flag, is_limit, future_return_1d
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FACTORS_DIR = PROJECT_ROOT / "data_cache/factors"
MARKET_DIR = PROJECT_ROOT / "data_cache/market_data/daily/stock_daily"
ML_FACTORS_DIR = PROJECT_ROOT / "data_cache/ml_data/factors"


def build_reverse_map() -> dict[str, str]:
    """Build our_name → comm_name reverse mapping from factor_mapping.py."""
    content = open(
        PROJECT_ROOT / "analysis_v2/factors/commercial/factor_mapping.py"
    ).read()
    pattern = (
        r'FactorMapping\(\s*"([^"]+)",\s*"[^"]+",\s*"([^"]+)",\s*"[^"]+",\s*"exact"'
    )
    matches = re.findall(pattern, content)
    reverse = {}
    for comm, our in matches:
        reverse.setdefault(our, comm)
    return reverse


def convert_symbol(sym):
    s = str(sym)
    return s.replace(".SZ", ".XSHE").replace(".SH", ".XSHG")


def export_year(args: argparse.Namespace) -> int:
    reverse_map = build_reverse_map()
    logger.info("Reverse mapping: %d entries", len(reverse_map))

    year = str(args.year)
    output_dir = ML_FACTORS_DIR / year
    output_dir.mkdir(parents=True, exist_ok=True)

    year_factor_dir = FACTORS_DIR / year
    if not year_factor_dir.is_dir():
        logger.error("No factor directory: %s", year_factor_dir)
        return 1

    all_dates = sorted(
        d.name
        for d in year_factor_dir.iterdir()
        if d.is_dir() and re.match(r"^\d{4}-\d{2}-\d{2}$", d.name)
    )
    target_dates = [d for d in all_dates if args.start <= d <= args.end]
    logger.info(
        "Target: %d trading days (%s ~ %s)", len(target_dates), args.start, args.end
    )

    success = 0
    skipped = 0
    failed = 0
    t0 = time.time()

    for _i, date_str in enumerate(target_dates):
        compact = date_str.replace("-", "")
        out_path = output_dir / f"factors_{compact}.csv"

        if out_path.exists() and not args.force:
            skipped += 1
            continue

        date_dir = year_factor_dir / date_str
        if not date_dir.is_dir():
            failed += 1
            continue

        parquet_files = sorted(date_dir.glob("factors_*.parquet"))
        if not parquet_files:
            failed += 1
            continue

        try:
            # Merge all factor parquet files for this date
            merged = None
            for fp in parquet_files:
                try:
                    df = pd.read_parquet(fp)
                    if (
                        df.empty
                        or "symbol" not in df.columns
                        or "date" not in df.columns
                    ):
                        continue
                    df["symbol"] = df["symbol"].astype(str).apply(convert_symbol)
                    # Keep only factor columns (exclude OHLCV/meta)
                    meta = {
                        "symbol",
                        "date",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                        "amount",
                        "turnover_rate",
                        "pre_close",
                        "change",
                        "change_pct",
                        "amplitude",
                        "adjust",
                        "_source",
                    }
                    factor_cols = [c for c in df.columns if c not in meta]
                    df_factors = df[["symbol", "date", *factor_cols]]

                    if merged is None:
                        merged = df_factors
                    else:
                        new_cols = [
                            c for c in df_factors.columns if c not in merged.columns
                        ]
                        if new_cols:
                            merged = merged.merge(
                                df_factors[["symbol", "date", *new_cols]],
                                on=["symbol", "date"],
                                how="outer",
                            )
                except Exception:
                    continue

            if merged is None or merged.empty:
                failed += 1
                continue

            # Apply reverse column mapping: our_name → commercial name
            rename_dict = {}
            for col in merged.columns:
                if col not in ("symbol", "date"):
                    comm = reverse_map.get(col)
                    if comm:
                        rename_dict[col] = comm
            merged = merged.rename(columns=rename_dict)

            # Rename symbol → instrument, date → trade_date
            merged = merged.rename(
                columns={"symbol": "instrument", "date": "trade_date"}
            )
            merged["trade_date"] = pd.to_datetime(merged["trade_date"]).dt.strftime(
                "%Y%m%d"
            )

            # Load market data (OHLCV) — deduplicate across adjust types (none/hfq/qfq)
            market_path = MARKET_DIR / f"date={date_str}" / "data.parquet"
            if market_path.exists():
                df_mkt = pd.read_parquet(
                    market_path,
                    columns=[
                        "symbol",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                        "amount",
                        "adjust",
                    ],
                )
                df_mkt["symbol"] = df_mkt["symbol"].astype(str).apply(convert_symbol)
                # Prefer 'none' adjust; drop duplicates
                df_mkt = df_mkt.sort_values(
                    "adjust", key=lambda s: s.map({"none": 0, "qfq": 1, "hfq": 2})
                )
                df_mkt = df_mkt.drop_duplicates(subset=["symbol"], keep="first")
                df_mkt = df_mkt.drop(columns=["adjust"])
                df_mkt = df_mkt.rename(columns={"symbol": "instrument"})
                merged = merged.merge(
                    df_mkt, on="instrument", how="outer", suffixes=("", "_mkt")
                )
                if "trade_date_mkt" in merged.columns:
                    merged["trade_date"] = merged["trade_date"].fillna(
                        merged["trade_date_mkt"]
                    )
                    merged = merged.drop(columns=["trade_date_mkt"])

            # Fill defaults for any missing columns
            for col in ["open", "high", "low", "close", "volume", "amount"]:
                if col not in merged.columns:
                    merged[col] = np.nan
            for col in ["is_suspended", "is_st", "risk_flag", "is_limit"]:
                if col not in merged.columns:
                    merged[col] = 0

            # Compute future_return_1d
            merged = merged.sort_values(["instrument", "trade_date"])
            merged["future_return_1d"] = merged.groupby("instrument")[
                "close"
            ].pct_change(-1)

            # Clean duplicates
            merged = merged.loc[:, ~merged.columns.duplicated()]

            # Write CSV
            merged.to_csv(out_path, index=False)

            # Also write consolidated factors.parquet for FactorStore compatibility
            # (full_compare.py reads from data_cache/factors/YYYY/YYYY-MM-DD/factors.parquet)
            consolidated_path = FACTORS_DIR / year / date_str / "factors.parquet"
            if not consolidated_path.exists() or args.force:
                cons_merged = None
                for fp in parquet_files:
                    try:
                        df = pd.read_parquet(fp)
                        if (
                            df.empty
                            or "symbol" not in df.columns
                            or "date" not in df.columns
                        ):
                            continue
                        if cons_merged is None:
                            cons_merged = df
                        else:
                            new_cols = [
                                c for c in df.columns if c not in cons_merged.columns
                            ]
                            if new_cols:
                                cons_merged = cons_merged.merge(
                                    df[["symbol", "date", *new_cols]],
                                    on=["symbol", "date"],
                                    how="outer",
                                )
                    except Exception:
                        continue
                if cons_merged is not None and not cons_merged.empty:
                    consolidated_path.parent.mkdir(parents=True, exist_ok=True)
                    cons_merged.to_parquet(str(consolidated_path), index=False)

            success += 1

            if success % 10 == 0:
                elapsed = time.time() - t0
                rate = success / elapsed
                remaining = (len(target_dates) - skipped - success - failed) / max(
                    rate, 0.01
                )
                logger.info(
                    "Exported %d/%d (%.1f/s, ~%.0fs left)",
                    success,
                    len(target_dates),
                    rate,
                    remaining,
                )

        except Exception as e:
            logger.error("Failed %s: %s", date_str, e)
            failed += 1

    elapsed = time.time() - t0
    logger.info(
        "Done: %d exported, %d skipped, %d failed (%.1fs)",
        success,
        skipped,
        failed,
        elapsed,
    )

    csv_files = sorted(output_dir.glob("*.csv"))
    logger.info("Total CSV files in %s: %d", output_dir, len(csv_files))
    if csv_files:
        sample = pd.read_csv(csv_files[0], nrows=2)
        logger.info(
            "Sample: %s → %d rows, %d cols",
            csv_files[0].name,
            sample.shape[0],
            sample.shape[1],
        )

    return 0 if failed == 0 else 1


def main():
    parser = argparse.ArgumentParser(
        description="Export 2026 factor parquet → commercial CSV"
    )
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--force", action="store_true", help="Overwrite existing")
    args = parser.parse_args()
    sys.exit(export_year(args))


if __name__ == "__main__":
    main()
