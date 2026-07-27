#!/usr/bin/env python3
"""Export 2026 factor parquet → Commercial CSV format (fast batch version).

Converts:
  data_cache/factors/2026/{date}/factors_*.parquet
  + data_cache/market_data/daily/stock_daily/date={date}/data.parquet
  → data_cache/ml_data/factors/2026/factors_{YYYYMMDD}.csv

Key transformations:
  - symbol: 000001.SZ → 000001.XSHE
  - date: YYYY-MM-DD → YYYYMMDD (trade_date)
  - column names: our → commercial via reverse FactorMapping
  - Append OHLCV columns
  - Compute future_return_1d from close
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FACTORS_DIR = PROJECT_ROOT / "data_cache/factors"
MARKET_DIR = PROJECT_ROOT / "data_cache/market_data/daily/stock_daily"
ML_FACTORS_DIR = PROJECT_ROOT / "data_cache/ml_data/factors"


def build_reverse_map() -> dict[str, str]:
    """Build our_name → comm_name reverse mapping."""
    content = open(PROJECT_ROOT / "analysis_v2/factors/commercial/factor_mapping.py").read()
    pattern = r'FactorMapping\(\s*"([^"]+)",\s*"[^"]+",\s*"([^"]+)",\s*"[^"]+",\s*"exact"'
    matches = re.findall(pattern, content)
    reverse = {}
    for comm, our in matches:
        reverse.setdefault(our, comm)
    return reverse


def export_year(args: argparse.Namespace) -> int:
    reverse_map = build_reverse_map()
    year = str(args.year)
    output_dir = ML_FACTORS_DIR / year
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect target dates
    year_factor_dir = FACTORS_DIR / year
    if not year_factor_dir.is_dir():
        logger.error("No factor directory: %s", year_factor_dir)
        return 1

    all_dates = sorted(
        d.name for d in year_factor_dir.iterdir()
        if d.is_dir() and re.match(r"^\d{4}-\d{2}-\d{2}$", d.name)
    )
    target_dates = [d for d in all_dates if args.start <= d <= args.end]
    logger.info("Target: %d trading days (%s ~ %s)", len(target_dates), args.start, args.end)

    con = duckdb.connect(config={"temp_directory": "/tmp/duckdb_export_2026"})

    success = 0
    skipped = 0
    failed = 0
    t0 = time.time()

    for i, date_str in enumerate(target_dates):
        compact = date_str.replace("-", "")
        out_path = output_dir / f"factors_{compact}.csv"

        if out_path.exists() and not args.force:
            skipped += 1
            continue

        date_dir = FACTORS_DIR / year / date_str
        if not date_dir.is_dir():
            failed += 1
            continue

        parquet_files = sorted(date_dir.glob("factors_*.parquet"))
        if not parquet_files:
            failed += 1
            continue

        try:
            # Read all factor files for this date into a single DataFrame
            merged = None
            for fp in parquet_files:
                try:
                    df = pd.read_parquet(fp)
                    if df.empty or "symbol" not in df.columns:
                        continue
                    if "date" not in df.columns:
                        continue

                    # Normalize date
                    if pd.api.types.is_datetime64_any_dtype(df["date"]):
                        df["date"] = df["date"].dt.strftime("%Y-%m-%d")
                    else:
                        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")

                    # Convert symbols: .SZ → .XSHE, .SH → .XSHG
                    df["symbol"] = df["symbol"].astype(str).str.replace(".SZ", ".XSHE", regex=False)
                    df["symbol"] = df["symbol"].str.replace(".SH", ".XSHG", regex=False)

                    # Build key for merging
                    df = df.set_index(["symbol"])

                    if merged is None:
                        merged = df
                    else:
                        # Join only new columns
                        new_cols = [c for c in df.columns if c not in merged.columns]
                        if new_cols:
                            merged = merged.join(df[new_cols], how="outer")
                except Exception:
                    continue

            if merged is None or merged.empty:
                failed += 1
                continue

            # Reset index → symbol column
            merged = merged.reset_index()
            merged = merged.rename(columns={"symbol": "instrument", "date": "trade_date"})

            # Apply reverse column mapping
            rename_dict = {}
            factor_col_names = [c for c in merged.columns if c not in ("instrument", "trade_date")]
            for our_name in factor_col_names:
                comm_name = reverse_map.get(our_name)
                if comm_name:
                    rename_dict[our_name] = comm_name
            merged = merged.rename(columns=rename_dict)

            # Add market data (OHLCV)
            market_path = MARKET_DIR / f"date={date_str}" / "data.parquet"
            if market_path.exists():
                df_mkt = pd.read_parquet(market_path, columns=["symbol", "open", "high", "low", "close", "volume", "amount", "turnover_rate"])
                df_mkt["symbol"] = df_mkt["symbol"].astype(str).str.replace(".SZ", ".XSHE", regex=False)
                df_mkt["symbol"] = df_mkt["symbol"].str.replace(".SH", ".XSHG", regex=False)
                df_mkt = df_mkt.rename(columns={"symbol": "instrument"})
                merged = merged.merge(df_mkt, on="instrument", how="outer", suffixes=("", "_mkt"))
                # Keep factor trade_date, fill from mkt
                if "trade_date_mkt" in merged.columns:
                    merged["trade_date"] = merged["trade_date"].fillna(merged["trade_date_mkt"])
                    merged = merged.drop(columns=["trade_date_mkt"])

            # Fill defaults for missing market columns
            for col in ["close", "volume", "amount", "open", "high", "low", "turnover_rate"]:
                if col not in merged.columns:
                    merged[col] = np.nan
            for col in ["is_suspended", "is_st", "risk_flag", "is_limit"]:
                if col not in merged.columns:
                    merged[col] = 0

            # Compute future_return_1d
            merged = merged.sort_values(["instrument", "trade_date"])
            merged["future_return_1d"] = merged.groupby("instrument")["close"].pct_change(-1)

            # Clean duplicates
            merged = merged.loc[:, ~merged.columns.duplicated()]

            # Write CSV via DuckDB COPY (fastest for large data)
            # Write intermediate parquet, then DuckDB COPY to CSV
            tmp_parquet = f"/tmp/export_intermediate_{compact}.parquet"
            merged.to_parquet(tmp_parquet, index=False, compression="snappy")

            # Use DuckDB to write CSV
            con.execute(f"""
                COPY (
                    SELECT * FROM read_parquet('{tmp_parquet}')
                ) TO '{str(out_path)}'
                (FORMAT CSV, HEADER true, DELIMITER ',', QUOTE '"')
            """)

            os.unlink(tmp_parquet)
            success += 1

            if success % 20 == 0:
                elapsed = time.time() - t0
                rate = max(success / elapsed, 0.01)
                remaining = (len(target_dates) - skipped - success - failed) / rate
                logger.info("Exported %d/%d (%.1f/s, ~%.0fs left)", success, len(target_dates), rate, remaining)

        except Exception as e:
            logger.error("Failed %s: %s", date_str, e)
            failed += 1

    elapsed = time.time() - t0
    logger.info("Done: %d exported, %d skipped, %d failed (%.1fs, %.1f/s)",
                success, skipped, failed, elapsed, success / max(elapsed, 0.1))

    csv_files = sorted(output_dir.glob("*.csv"))
    logger.info("CSV files in %s: %d", output_dir, len(csv_files))

    con.close()
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export 2026 factor parquet → commercial CSV")
    parser.add_argument("--start", default="2026-01-01", help="Start date")
    parser.add_argument("--end", default="2026-06-30", help="End date")
    parser.add_argument("--year", type=int, default=2026, help="Year to export")
    parser.add_argument("--force", action="store_true", help="Overwrite existing")
    args = parser.parse_args()
    sys.exit(export_year(args))