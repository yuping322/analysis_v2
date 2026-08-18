#!/usr/bin/env python3
"""
Add/refresh future_return_1d column to all consolidated factor parquet files.

Always computes future_return_1d from market data (close prices) rather than
relying on existing column. This maximizes coverage.

Usage:
  python scripts/add_future_return.py                       # all years
  python scripts/add_future_return.py --years 2024 2026     # specific years
  python scripts/add_future_return.py --dry-run              # preview only
"""

from __future__ import annotations

import argparse
import os
import time

import duckdb

from analysis_v2.core.config import MARKET_DATA_DIR, ML_FACTORS_ALL_DIR

MARKET_GLOB = os.path.join(
    str(MARKET_DATA_DIR), "daily", "stock_daily", "**", "*.parquet"
)


def compute_future_returns(con: duckdb.DuckDBPyConnection) -> int:
    """Compute future_return_1d for all stocks x dates from market data."""
    print("  Loading market data & computing future_return_1d...", flush=True)
    t0 = time.time()

    con.execute(f"""
        CREATE TABLE fr AS
        WITH ranked AS (
            SELECT CAST(date AS DATE) AS date, symbol, close,
                   LEAD(close) OVER (
                       PARTITION BY symbol ORDER BY CAST(date AS DATE)
                   ) AS close_next
            FROM read_parquet('{MARKET_GLOB}',
                              hive_partitioning=true, union_by_name=true)
            WHERE close IS NOT NULL AND close > 0 AND symbol IS NOT NULL
        )
        SELECT date, symbol,
               (close_next / close) - 1 AS future_return_1d
        FROM ranked
        WHERE close_next IS NOT NULL
        ORDER BY date, symbol
    """)

    cnt = con.execute("SELECT count(*) FROM fr").fetchone()[0]
    elapsed = time.time() - t0
    print(f"  -> {cnt:,} future_return_1d rows computed ({elapsed:.1f}s)", flush=True)
    return cnt


def update_year(
    con: duckdb.DuckDBPyConnection,
    year: str,
    dry_run: bool = False,
) -> int:
    """Replace future_return_1d in all consolidated files for a year."""
    year_dir = os.path.join(str(ML_FACTORS_ALL_DIR), year)
    if not os.path.isdir(year_dir):
        print(f"  {year_dir} does not exist, skip")
        return 0

    glob_pattern = os.path.join(year_dir, "factors_*.parquet")
    t0 = time.time()

    # Always re-compute FR from market data; drop existing FR first
    # Step 1: Drop existing FR if present, join with market FR
    con.execute(f"""
        CREATE TABLE factors_fixed AS
        SELECT f.* EXCLUDE (future_return_1d),
               fr.future_return_1d
        FROM read_parquet('{glob_pattern}', union_by_name=true) f
        LEFT JOIN fr
        ON CAST(f.date AS DATE) = fr.date AND LOWER(f.symbol) = fr.symbol
    """)

    stats = con.execute("""
        SELECT min(DATE(date))::VARCHAR, max(DATE(date))::VARCHAR,
               count(*), count(future_return_1d)
        FROM factors_fixed
    """).fetchone()

    elapsed = time.time() - t0
    print(
        f"  {year}: {stats[2]:,} rows ({stats[0]} -> {stats[1]}), "
        f"{stats[3]:,} future_return_1d ({stats[3] / max(stats[2], 1) * 100:.1f}%) "
        f"({elapsed:.1f}s)",
        flush=True,
    )

    if dry_run:
        con.execute("DROP TABLE factors_fixed")
        return stats[2]

    # Step 2: Write back as individual date files
    t1 = time.time()
    dates = con.execute("""
        SELECT DISTINCT DATE(date) AS d FROM factors_fixed ORDER BY d
    """).fetchall()

    written = 0
    for (d,) in dates:
        date_str = d.strftime("%Y%m%d")
        out_path = os.path.join(year_dir, f"factors_{date_str}.parquet")
        con.execute(f"""
            COPY (
                SELECT * FROM factors_fixed
                WHERE DATE(date) = '{d}'
            ) TO '{out_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        written += 1

    con.execute("DROP TABLE factors_fixed")
    elapsed = time.time() - t1
    print(f"  -> wrote {written} files ({elapsed:.1f}s)", flush=True)
    return stats[2]


def main():
    parser = argparse.ArgumentParser(
        description="Add future_return_1d to consolidated factor parquets"
    )
    parser.add_argument("--years", nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    years = args.years or sorted(
        d
        for d in os.listdir(str(ML_FACTORS_ALL_DIR))
        if os.path.isdir(os.path.join(str(ML_FACTORS_ALL_DIR), d)) and d.isdigit()
    )

    print(f"Years: {years}")
    print(f"Mode: {'DRY RUN' if args.dry_run else 'WRITE'}")
    print()

    con = duckdb.connect()

    # Step 1: Build FR table once from all market data
    compute_future_returns(con)
    print()

    # Step 2: Process each year
    total = 0
    for y in years:
        print(f"  {'=' * 60}")
        total += update_year(con, y, dry_run=args.dry_run)
        print()

    print(f"Total: {total:,} rows, {len(years)} years")


if __name__ == "__main__":
    main()
