"""Fast recompute of factors_defense_value for one date.

Bypasses factor_batch.compute_batch (which is slow for full universe due to
SessionDataSource overhead) and directly reads stock_valuation via DuckDB,
then computes the 6 defense_value factors in pure pandas.

Usage:
    uv run python scripts/data/redo_defense_value_factors.py --date 2026-07-22
    uv run python scripts/data/redo_defense_value_factors.py --date 2026-07-22 --out /custom/path.parquet
"""
from __future__ import annotations

import argparse
import logging
import pathlib
import sys
import time

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("redo_defense_value")


def _read_sv(con: duckdb.DuckDBPyConnection, target_date: str) -> pd.DataFrame:
    """Read stock_valuation parquet for the 30 days ending at target_date.

    DuckDB glob over hive-partitioned parquet is the fast path.
    """
    sql = f"""
        SELECT symbol, date, pe_ratio, pe_ttm, pb_ratio, ps_ratio, pcf_ratio
        FROM read_parquet(
            'data_cache/market_data/daily/stock_valuation/date=*/data.parquet',
            hive_partitioning=true, union_by_name=true
        )
        WHERE date <= DATE '{target_date}'
          AND date >= DATE '{target_date}' - INTERVAL 30 DAY
        ORDER BY date
    """
    return con.execute(sql).df()


def _compute_defense_value(df: pd.DataFrame, target_date: str) -> pd.DataFrame:
    """Compute 6 defense_value factor columns from long sv panel.

    Each factor: per-date cross-section. Output is one row per (symbol, date)
    with factor columns populated; caller should pivot to wide.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["symbol", "date"])

    pe = df["pe_ratio"].clip(lower=1e-10)
    df["value_earnings_yield"] = 1.0 / pe
    df.loc[~np.isfinite(df["value_earnings_yield"]), "value_earnings_yield"] = np.nan

    pb = df["pb_ratio"].replace(0, np.nan)
    df["value_book_to_price"] = 1.0 / pb
    df.loc[~np.isfinite(df["value_book_to_price"]), "value_book_to_price"] = np.nan
    df["value_pb_raw"] = np.log(pb.clip(lower=1.0))

    ps = df["ps_ratio"].replace(0, np.nan)
    df["value_ps_inv"] = 1.0 / ps
    df.loc[~np.isfinite(df["value_ps_inv"]), "value_ps_inv"] = np.nan

    pcf = df["pcf_ratio"].replace(0, np.nan)
    df["value_pcf_inv"] = 1.0 / pcf
    df.loc[~np.isfinite(df["value_pcf_inv"]), "value_pcf_inv"] = np.nan

    val_cols = ["value_earnings_yield", "value_book_to_price",
                "value_ps_inv", "value_pcf_inv"]
    df[val_cols] = df[val_cols].astype(float)
    pct = df.groupby("date")[val_cols].rank(pct=True)
    pct.columns = [f"_pct_{c}" for c in val_cols]
    df = pd.concat([df, pct], axis=1)
    df["value_composite"] = df[[f"_pct_{c}" for c in val_cols]].mean(axis=1, skipna=True)
    df = df.drop(columns=[f"_pct_{c}" for c in val_cols])

    out_cols = ["symbol", "date"] + val_cols + ["value_pb_raw", "value_composite"]
    df = df[out_cols]
    df = df.dropna(subset=["symbol"]).drop_duplicates(["symbol", "date"], keep="last")
    df = df.sort_values(["symbol", "date"])
    df[val_cols + ["value_pb_raw", "value_composite"]] = (
        df.groupby("symbol")[val_cols + ["value_pb_raw", "value_composite"]].ffill()
    )
    last_per_symbol = (
        df[df["date"] <= pd.Timestamp(target_date)]
        .sort_values("date")
        .groupby("symbol", as_index=False)
        .tail(1)
    )
    return last_per_symbol


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True, help="target date YYYY-MM-DD")
    parser.add_argument(
        "--out",
        default=None,
        help="output parquet path (default: data_cache/factors/{yyyy}/{date}/factors_defense_value.parquet)",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    con = duckdb.connect()
    df = _read_sv(con, args.date)
    log.info("read_sv: %d rows, %.1fs", len(df), time.perf_counter() - t0)

    t1 = time.perf_counter()
    per_symbol = _compute_defense_value(df, args.date)
    log.info("compute: %d symbols, %.1fs", len(per_symbol), time.perf_counter() - t1)

    factor_cols = [c for c in per_symbol.columns if c not in ("symbol", "date")]
    wide = per_symbol[["symbol"] + factor_cols].copy()
    wide["date"] = pd.Timestamp(args.date)
    wide = wide[["date", "symbol"] + factor_cols]
    log.info("wide: shape=%s", wide.shape)
    log.info(
        "NaN per col: %s",
        {c: int(wide[c].isna().sum()) for c in factor_cols},
    )

    out_path = pathlib.Path(
        args.out
        or f"data_cache/factors/{args.date[:4]}/{args.date}/factors_defense_value.parquet"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(out_path, index=False)
    log.info("wrote %s (%.1f KB)", out_path, out_path.stat().st_size / 1024)


if __name__ == "__main__":
    main()
