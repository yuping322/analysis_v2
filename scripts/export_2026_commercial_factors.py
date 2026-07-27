#!/usr/bin/env python3
"""Export 2026 factor parquet files → Commercial CSV format for dim_scores/factor_comparison.

Converts:
  data_cache/factors/2026/{date}/factors_*.parquet  (our internal format)
  data_cache/market_data/daily/stock_daily/date={date}/data.parquet  (OHLCV)
  → data_cache/ml_data/factors/2026/factors_{YYYYMMDD}.csv  (commercial CSV format)

Uses DuckDB for bulk CSV writing (fastest path).
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from pathlib import Path

import duckdb

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FACTORS_DIR = PROJECT_ROOT / "data_cache/factors"
MARKET_DIR = PROJECT_ROOT / "data_cache/market_data/daily/stock_daily"
ML_FACTORS_DIR = PROJECT_ROOT / "data_cache/ml_data/factors"


def _build_reverse_mapping() -> dict[str, str]:
    """Build our_name → comm_name reverse mapping from factor_mapping.py."""
    from analysis_v2.factors.commercial.factor_mapping import FactorMapping
    import inspect
    # Read factor_mapping source directly (faster than import inspection)
    content = open(PROJECT_ROOT / "analysis_v2/factors/commercial/factor_mapping.py").read()
    pattern = r'FactorMapping\(\s*"([^"]+)",\s*"[^"]+",\s*"([^"]+)",\s*"[^"]+",\s*"exact"'
    matches = re.findall(pattern, content)
    reverse = {}
    for comm, our in matches:
        if our not in reverse:
            reverse[our] = comm
    return reverse


def export_2026(args: argparse.Namespace) -> int:
    reverse_map = _build_reverse_mapping()
    logger.info("Reverse mapping: %d entries", len(reverse_map))

    con = duckdb.connect(database=":memory:", config={"temp_directory": "/tmp/duckdb_export_2026"})

    # ── Step 1: Read all 2026 factor partitions into DuckDB ────────────────────
    logger.info("Reading 2026 factor parquet files into DuckDB...")
    t0 = time.time()

    # Build a unified factors view by reading all format for 2026
    # Our factor data is in date-partitioned directories with multiple file per day
    # We need to: (1) read all factor files, (2) merge on symbol+date, (3) rename cols

    # Read factor parquet directory tree
    year_dir = FACTORS_DIR / "2026"

    # We'll process each day by reading all its factor parquet files and merging
    # Use a staging approach: write intermetiate data to temp, then CSV export

    # Build mapping SQL for column rename
    rename_exprs = []
    for our_name, comm_name in reverse_map.items():
        rename_exprs.append(f'"{our_name}" AS "{comm_name}"')
    rename_sql = ",\n    ".join(rename_exprs)

    # Symbols not in reverse map: keep as-is
    # We'll handle this by: SELECT symbol->instrument, date->trade_date, * then apply mapping

    # For efficiency, we'll process date-by-date but use DuckDB's CSV writer
    all_dates = sorted([d.name for d in year_dir.iterdir()
                        if d.is_dir() and re.match(r"^\d{4}-\d{2}-\d{2}$", d.name)])

    start_str = args.start
    end_str = args.end
    target_dates = [d for d in all_dates if start_str <= d <= end_str]
    logger.info("Target dates (%s ~ %s): %d", start_str, end_str, len(target_dates))

    if not target_dates:
        logger.error("No dates found in range")
        return 1

    output_dir = ML_FACTORS_DIR / str(args.year)
    output_dir.mkdir(parents=True, exist_ok=True)

    skip_cols = {"symbol", "date", "open", "high", "low", "close", "volume",
                  "turnover_rate", "pre_close", "change", "change_pct", "amplitude",
                  "adjust", "_source"}

    success = 0
    skipped = 0
    failed = 0

    # ── Step 2: Export each day ──────────────────────────────────────────────────
    for date_str in target_dates:
        compact = date_str.replace("-", "")
        out_path = output_dir / f"factors_{compact}.csv"

        if out_path.exists() and not args.force:
            skipped += 1
            continue

        date_dir = FACTORS_DIR / "2026" / date_str
        if not date_dir.is_dir():
            # Check market data dir as fallback
            market_dir_date = MARKET_DIR / f"date={date_str}"
            if market_dir_date.exists():
                # Market data exists but no factors - skip
                pass
            failed += 1
            continue

        parquet_files = sorted(date_dir.glob("factors_*.parquet"))
        if not parquet_files:
            failed += 1
            continue

        try:
            # Read all factor files for this date using pandas + merge on symbol+date
            import pandas as pd

            dfs = {}
            for fp in parquet_files:
                try:
                    df = pd.read_parquet(fp, columns=None)
                    if df.empty or "symbol" not in df.columns:
                        continue
                    if "date" not in df.columns:
                        continue
                    # Normalize date
                    if pd.api.types.is_datetime64_any_dtype(df["date"]):
                        df["date"] = df["date"].dt.strftime("%Y-%m-%d")
                    else:
                        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                    for fpath_key, col in df.items():
                        pass
                    # Track which columns come from which file (for conflict resolution)
                    for col_name in df.columns:
                        if col_name == "symbol" or col_name == "date":
                            continue
                        if col_name not in dfs:
                            dfs[col_name] = df[col_name]
                        else:
                            # Merge: prefer earlier file (backfill order), fill NaN
                            existing = dfs[col_name]
                            # Need to align by symbol
                            merged = pd.DataFrame({"symbol": df["symbol"], "date": df["date"]})
                            if col_name in merged.columns:
                                merged = merged.drop(columns=[col_name])
                            merged[col_name] = df[col_name]
                            # Outer merge with existing
                            dfs[col_name] = existing.to_frame().reset_index(drop=True).merge(
                                merged, on=["symbol", "date"], how="outer"
                            )[col_name].fillna(existing)
                except Exception as e:
                    logger.debug("Skip %s: %s", fp.name, e)
                    continue

            if not dfs:
                failed += 1
                continue

            # Build merged factors DataFrame
            factor_df = pd.DataFrame({"symbol": list(dfs.values())[0].index, "date": list(dfs.values())[0].index})
            # Actually just merge all series by symbol+date index
            factor_parts = [df for col_name, df in dfs.items()]
            # Find the base from first set of symbols
            first_col = list(dfs.values())[0]
            factor_df = pd.DataFrame({"symbol": first_col.index, "date": first_col.index})
            factor_df["symbol"] = first_col.index

            # Actually df columns have symbol values as index... let me fix this
            # Each df in dfs is a Series with MultiIndex (symbol, date) or just index
            # Let me redo the merge logic more carefully

            # Use DuckDB approach instead:
            # Write all factor data to temp parquet, then use DuckDB to select + rename + write CSV

            break  # Disabled for now, using simpler approach below

        except Exception as e:
            logger.error("Failed %s: %s", date_str, e)
            failed += 1
            continue

    return 0  # Placeholder - actual logic below


def main(argv: list[str] | None = None) -> int:
    # Use simpler, fast approach
    reverse_map = _build_reverse_mapping()
    logger.info("Reverse mapping: %d entries", len(reverse_map))

    con = duckdb.connect(database=":memory:")
    con.execute("SET temp_directory = '/tmp/duckdb_export_2026'")

    FACTORS_DIR = PROJECT_ROOT / "data_cache/factors"
    MARKET_DIR = PROJECT_ROOT / "data_cache/market_data/daily/stock_daily"
    ML_FACTORS_DIR = PROJECT_ROOT / "data_cache/ml_data/factors"

    year_dir = FACTORS_DIR / "2026"
    all_dates = sorted([d.name for d in year_dir.iterdir()
                        if d.is_dir() and re.match(r"^\d{4}-\d{2}-\d{2}$", d.name)])
    target_dates = [d for d in all_dates if args.start <= d <= args.end]

    output_dir = ML_FACTORS_DIR / str(args.year)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build rename SQL for DuckDB
    rename_pairs = []
    for our_name, comm_name in reverse_map.items():
        rename_pairs.append(f'"{our_name}" AS "{comm_name}"')
    rename_sql = ",\n    ".join(rename_pairs)

    skip_cols = {"symbol", "date", "open", "high", "low", "close", "volume",
                  "turnover_rate", "pre_close", "change", "change_pct", "amplitude",
                  "adjust", "_source"}

    success = 0
    skipped = 0
    failed = 0
    t0 = time.time()

    for i, date_str in enumerate(target_dates):
        compact = date_str.replace("-", "")
        out_path = output_dir / f"factors_{compact}.csv"

        if out_path.exists() and not args.force:
            skipped += 1
            if (i + 1) % 20 == 0:
                logger.info("Progress: %d/%d done (%d skipped)", i + 1, len(target_dates), skipped)
            continue

        date_dir = FACTORS_DIR / "2026" / date_str
        if not date_dir.is_dir():
            failed += 1
            continue

        parquet_files = sorted(date_dir.glob("factors_*.parquet"))
        if not parquet_files:
            failed += 1
            continue

        try:
            # Build DuckDB SQL to merge all factor files and write CSV
            # 1. Read market data (OHLCV)
            market_path = MARKET_DIR / f"date={date_str}" / "data.parquet"
            if market_path.exists():
                market_sql = f"""
                SELECT
                    symbol AS instrument,
                    '{compact.replace("-", "")}' AS trade_date,
                    close, volume, amount,
                    open, high, low, turnover_rate,
                    0 AS is_suspended,
                    0 AS is_st,
                    0 AS risk_flag,
                    0 AS is_limit
                FROM read_parquet('{market_path}')
                """
            else:
                # No market data - still export factors without OHLCV
                market_sql = "SELECT NULL::VARCHAR AS instrument, NULL::VARCHAR AS trade_date, " \
                    "NULL::DOUBLE AS close, NULL::DOUBLE AS volume, NULL::DOUBLE AS amount, " \
                    "NULL::DOUBLE AS open, NULL::DOUBLE AS high, NULL::DOUBLE AS low, NULL::DOUBLE AS turnover_rate, " \
                    "0 AS is_suspended, 0 AS is_st, 0 AS risk_flag, 0 AS is_limit WHERE 1=0"

            # 2. Read factor data from all parquet files for this date
            # We need to: read each parquet, rename columns via reverse_map, then join on symbol
            factor_sqls = []
            for fp in parquet_files:
                # Build column list + rename
                # DuckDB can read parquet and we rename columns
                fp_str = str(fp)
                # Get all columns from this file
                file_cols = con.execute(f"SELECT column_name FROM duckdb_columns() WHERE file_path = '{fp_str}'").fetchall()
                # Actually simpler: just SELECT * and rename specific columns
                col_sql = f"SELECT * FROM read_parquet('{fp_str}')"
                # We'll handle renaming at the outer merge level
                factor_sqls.append(f"({col_sql}) AS t{i}")

            # 3. Merge all factor files on symbol+date (outer join)
            if len(factor_sqls) == 1:
                factors_merged = factor_sqls[0] + f" t0"
            else:
                factors_merged = " FULL JOIN ".join(factor_sqls)
                factors_merged += " USING (symbol, date)"

            # 4. Combine: rename symbols, rename columns, add market data, add future_return_1d
            full_sql = f"""
            WITH factors_raw AS (
                {factors_merged}
            ),
            factors_sym AS (
                SELECT
                    CASE
                        WHEN symbol LIKE '%.SZ' THEN REPLACE(symbol, '.SZ', '.XSHE')
                        WHEN symbol LIKE '%.SH' THEN REPLACE(symbol, '.SH', '.XSHG')
                        ELSE symbol
                    END AS instrument,
                    date,
                    {rename_sql if rename_sql else '*'}
                FROM factors_raw
            ),
            market_data AS ({market_sql}),
            combined AS (
                SELECT
                    f.instrument,
                    f.trade_date,
                    f.*,
                    md.close, md.volume, md.amount,
                    md.open, md.high, md.low, md.turnover_rate,
                    md.is_suspended, md.is_st, md.risk_flag, md.is_limit
                FROM factors_sym f
                LEFT JOIN market_data md
                    ON f.instrument = md.instrument AND f.trade_date = md.trade_date
            ),
            with_future_return AS (
                SELECT *,
                    CASE WHEN close IS NOT NULL AND close > 0
                        THEN (LEAD(close) OVER (PARTITION BY instrument ORDER BY trade_date) / close) - 1
                        ELSE NULL
                    END AS future_return_1d
                FROM combined
            )
            SELECT * FROM with_future_return
            """

            # Write CSV using DuckDB COPY
            out_path_str = str(out_path)
            con.execute(f"""
                COPY ({full_sql})
                TO '{out_path_str}'
                (FORMAT CSV, HEADER true, DELIMITER ',', QUOTE '"')
            """)

            success += 1
            if success % 10 == 0:
                elapsed = time.time() - t0
                rate = success / elapsed
                remaining = (len(target_dates) - skipped - success - failed) / rate
                logger.info(
                    "Exported %d/%d (%.1f/s, ~%.0fs remaining)",
                    success, len(target_dates), rate, remaining,
                )

        except Exception as e:
            logger.error("Failed %s: %s", date_str, e)
            failed += 1

    elapsed = time.time() - t0
    logger.info(
        "Done: %d exported, %d skipped, %d failed (%.1fs total, %.1f/s)",
        success, skipped, failed, elapsed, success / elapsed if success > 0 else 0,
    )

    # Verify output
    csv_files = sorted(output_dir.glob("*.csv"))
    logger.info("CSV files produced: %d", len(csv_files))
    if csv_files:
        sample = con.execute(f"SELECT * FROM read_csv_auto('{csv_files[0]}') LIMIT 2").fetch_arrow_table()
        logger.info("Sample shape: %d rows, %d cols",
                    sample.num_rows, sample.num_columns)

    con.close()
    return 0 if failed == 0 else 1


def _run_batch_export(args):
    """Fast batch export using DuckDB memory pipeline."""
    reverse_map = _build_reverse_mapping()
    logger.info("Reverse mapping: %d entries", len(reverse_map))

    con = duckdb.connect(database=":memory:")
    FACTORS_DIR = PROJECT_ROOT / "data_cache/factors"
    MARKET_DIR = PROJECT_ROOT / "data_cache/market_data/daily/stock_daily"
    ML_FACTORS_DIR = PROJECT_ROOT / "data_cache/ml_data/factors"
    output_dir = ML_FACTORS_DIR / str(args.year)
    output_dir.mkdir(parents=True, exist_ok=True)

    year_dir = FACTORS_DIR / "2026"
    all_dates = sorted([d.name for d in year_dir.iterdir()
                        if d.is_dir() and re.match(r"^\d{4}-\d{2}-\d{2}$", d.name)])
    target_dates = [d for d in all_dates if args.start <= d <= args.end]
    logger.info("Target dates: %d", len(target_dates))

    # Batch approach: write intermediate parquet per day then CSV
    skip_cols_internal = {"symbol", "date", "open", "high", "low", "close", "volume",
                         "turnover_rate", "adjust", "_source"}

    import pandas as pd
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

        date_dir = FACTORS_DIR / "2026" / date_str
        if not date_dir.is_dir():
            failed += 1
            continue

        parquet_files = sorted(date_dir.glob("factors_*.parquet"))
        if not parquet_files:
            failed += 1
            continue

        try:
            # Read market data
            df_market = None
            market_path = MARKET_DIR / f"date={date_str}" / "data.parquet"
            if market_path.exists():
                df_market = pd.read_parquet(market_path, columns=["symbol", "open", "high", "low", "close", "volume", "amount", "turnover_rate"])

            # Merge all factor files on symbol+date
            factor_df = None
            for fp in parquet_files:
                try:
                    df = pd.read_parquet(fp)
                    if df.empty or "symbol" not in df.columns or "date" not in df.columns:
                        continue
                    # Normalize date
                    if pd.api.types.is_datetime64_any_dtype(df["date"]):
                        df["date"] = df["date"].dt.strftime("%Y-%m-%d")
                    else:
                        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

                    # Convert symbols
                    df["symbol"] = df["symbol"].str.replace(".SZ", ".XSHE", regex=False)
                    df["symbol"] = df["symbol"].str.replace(".SH", ".XSHG", regex=False)

                    # Keep only factor columns (not OHLCV - those come from market data)
                    factor_cols = [c for c in df.columns if c not in skip_cols_internal]
                    df = df[["symbol", "date"] + factor_cols]

                    if factor_df is None:
                        factor_df = df
                    else:
                        # Merge with outer join to add new columns
                        new_cols = [c for c in df.columns if c not in factor_df.columns]
                        if new_cols:
                            df_sub = df[["symbol", "date"] + new_cols]
                            factor_df = factor_df.merge(df_sub, on=["symbol", "date"], how="outer")

                except Exception as e:
                    logger.debug("Skip %s: %s", fp.name, e)
                    continue

            if factor_df is None:
                failed += 1
                continue

            # Rename columns using reverse mapping
            rename_cols = {}
            factor_col_names = [c for c in factor_df.columns if c not in ("symbol", "date")]
            for our_name in factor_col_names:
                comm_name = reverse_map.get(our_name)
                if comm_name:
                    rename_cols[our_name] = comm_name
            factor_df = factor_df.rename(columns=rename_cols)

            # Rename symbol → instrument, date → trade_date
            factor_df = factor_df.rename(columns={"symbol": "instrument", "date": "trade_date"})

            # Merge with market data (outer join to keep all rows)
            if df_market is not None:
                df_market = df_market.copy()
                df_market["symbol"] = df_market["symbol"].str.replace(".SZ", ".XSHE", regex=False)
                df_market["symbol"] = df_market["symbol"].str.replace(".SH", ".XSHG", regex=False)
                df_market = df_market.rename(columns={"symbol": "instrument"})

                # Convert date format for market data
                if pd.api.types.is_datetime64_any_dtype(df_market["instrument"]):
                    pass  # symbol is already string

                # Outer merge: left factor dataframe with right market data on instrument
                factor_df = factor_df.merge(df_market, on="instrument", how="outer", suffixes=("", "_mkt"))

                # Keep the original trade_date, fill from mkt if missing
                if "trade_date_mkt" in factor_df.columns:
                    factor_df["trade_date"] = factor_df["trade_date"].fillna(factor_df["trade_date_mkt"])
                    factor_df = factor_df.drop(columns=["trade_date_mkt"])
            else:
                # Fill market columns with defaults
                for col in ["close", "volume", "amount", "open", "high", "low", "turnover_rate"]:
                    if col not in factor_df.columns:
                        factor_df[col] = np.nan
                for col in ["is_suspended", "is_st", "risk_flag", "is_limit"]:
                    if col not in factor_df.columns:
                        factor_df[col] = 0

            # Compute future_return_1d
            factor_df = factor_df.sort_values(["instrument", "trade_date"])
            factor_df["future_return_1d"] = factor_df.groupby("instrument")["close"].pct_change(-1)

            # Remove duplicate columns
            factor_df = factor_df.loc[:, ~factor_df.columns.duplicated()]

            # Write CSV using pyarrow (much faster than pandas)
            write_table = pa.Table.from_pandas(factor_df, preserve_index=False)
            pq.write_table(write_table, pa.CompressionOutputStream(
                open(str(out_path), 'wb'),
                codec='ZSTD'
            ))

            # Actually write CSV properly
            factor_df.to_csv(out_path, index=False, float_format="%.6f")

            success += 1
            if success % 20 == 0:
                elapsed = time.time() - t0
                logger.info("Progress: %d exported (%d/s)", success, success / elapsed)

        except Exception as e:
            logger.error("Failed %s: %s", date_str, e)
            failed += 1

    elapsed = time.time() - t0
    logger.info("Done: %d exported, %d skipped, %d failed (%.1fs)", success, skipped, failed, elapsed)
    return 0


if __name__ == "__main__":
    main()