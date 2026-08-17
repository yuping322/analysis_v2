"""Fast recompute of `beta_raw_extra` for one date.

Bypasses SessionDataSource (which was hitting the index_daily schema-drift
bug - now fixed in analysis_v2/data/session_cache.py) and reads inputs
directly via DuckDB. Patches the existing factors_risk_factors.parquet so
the other 12 working risk factors are preserved.

NOTE: stock_daily has 3 rows per (date, symbol) for adjust=none/qfq/hfq.
We MUST filter to adjust='qfq' (forward-adjusted, preferred for backtests)
because mixing the 3 gives insane pct_change from 10.x to 2057.x.

Usage:
    uv run python scripts/data/redo_risk_factors.py --date 2026-07-22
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
log = logging.getLogger("redo_risk_factors")

MARKET_INDEX = "000300.SH"
LOOKBACK_DAYS = 500
BETA_WINDOW = 252
BETA_MIN_PERIODS = 20


def _read_market_close(con, target_date):
    sql = f"""
        SELECT date, close
        FROM read_parquet(
            'data_cache/market_data/daily/index_daily/date=*/data.parquet',
            hive_partitioning=true, union_by_name=true
        )
        WHERE ts_code = '{MARKET_INDEX}'
          AND date <= DATE '{target_date}'
        ORDER BY date DESC
        LIMIT {LOOKBACK_DAYS}
    """
    df = con.execute(sql).df()
    if df.empty:
        raise RuntimeError(f"no market index data for {MARKET_INDEX}")
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates("date", keep="last").sort_values("date")
    return pd.Series(
        df["close"].values,
        index=pd.DatetimeIndex(df["date"]),
        name="market_close",
    )


def _read_stock_close_wide(con, target_date, symbols):
    """Wide-form (date x symbol) qfq-adjusted close prices for the 500 days ending at target_date."""
    sym_list = ", ".join(f"'{s}'" for s in symbols)
    sql = f"""
        SELECT date, symbol, close
        FROM read_parquet(
            'data_cache/market_data/daily/stock_daily/date=*/data.parquet',
            hive_partitioning=true, union_by_name=true
        )
        WHERE symbol IN ({sym_list})
          AND date <= DATE '{target_date}'
          AND adjust = 'qfq'
        QUALIFY ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY date DESC) <= {LOOKBACK_DAYS}
    """
    df = con.execute(sql).df()
    df["date"] = pd.to_datetime(df["date"])
    wide = df.pivot_table(
        index="date", columns="symbol", values="close", aggfunc="last"
    )
    return wide.sort_index()


def _compute_beta(stock_ret_wide, market_ret):
    market_ret_aligned = market_ret.reindex(stock_ret_wide.index).ffill()
    m_var = market_ret_aligned.rolling(BETA_WINDOW, min_periods=BETA_MIN_PERIODS).var()
    betas = {}
    for sym in stock_ret_wide.columns:
        s_ret = stock_ret_wide[sym].reindex(market_ret_aligned.index)
        cov = s_ret.rolling(BETA_WINDOW, min_periods=BETA_MIN_PERIODS).cov(
            market_ret_aligned
        )
        var_safe = m_var.replace(0, np.nan)
        betas[sym] = cov / var_safe
    return pd.DataFrame(betas, index=stock_ret_wide.index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True)
    parser.add_argument("--factors-path", default=None)
    parser.add_argument("--symbols-file", default="all_symbols.txt")
    args = parser.parse_args()

    target_date = args.date
    factors_path = pathlib.Path(
        args.factors_path
        or f"data_cache/factors/{target_date[:4]}/{target_date}/factors_risk_factors.parquet"
    )
    if not factors_path.exists():
        log.error("missing %s - cannot patch", factors_path)
        raise SystemExit(1)

    symbols = [
        s.strip().upper()
        for s in pathlib.Path(args.symbols_file).read_text().splitlines()
        if s.strip()
    ]
    log.info("symbols: %d", len(symbols))

    con = duckdb.connect()
    t0 = time.perf_counter()
    market_close = _read_market_close(con, target_date)
    log.info(
        "market close: %d days, %.1fs", len(market_close), time.perf_counter() - t0
    )

    market_ret = market_close.pct_change()
    market_ret.name = "market_ret"

    t0 = time.perf_counter()
    stock_wide = _read_stock_close_wide(con, target_date, symbols)
    log.info("stock wide: shape=%s, %.1fs", stock_wide.shape, time.perf_counter() - t0)

    t0 = time.perf_counter()
    stock_ret_wide = stock_wide.pct_change()
    betas = _compute_beta(stock_ret_wide, market_ret)
    log.info("beta compute: shape=%s, %.1fs", betas.shape, time.perf_counter() - t0)

    last_per_symbol = betas.iloc[-1]
    out_df = pd.DataFrame(
        {
            "symbol": last_per_symbol.index,
            "date": pd.Timestamp(target_date),
            "beta_raw_extra": last_per_symbol.values,
        }
    )
    log.info(
        "beta_raw_extra valid=%d/%d (%.1f%%) min=%.3f max=%.3f mean=%.3f",
        out_df["beta_raw_extra"].notna().sum(),
        len(out_df),
        100 * out_df["beta_raw_extra"].notna().mean(),
        out_df["beta_raw_extra"].min(),
        out_df["beta_raw_extra"].max(),
        out_df["beta_raw_extra"].mean(),
    )

    existing = pd.read_parquet(factors_path)
    log.info("existing factors_risk_factors: shape=%s", existing.shape)

    if "beta_raw_extra" in existing.columns:
        existing = existing.drop(columns=["beta_raw_extra"])
    existing["date"] = pd.to_datetime(existing["date"])
    out_df["date"] = pd.to_datetime(out_df["date"])
    merged = existing.merge(out_df, on=["symbol", "date"], how="left")
    log.info("merged: shape=%s", merged.shape)
    log.info(
        "beta_raw_extra NaN: %d/%d",
        merged["beta_raw_extra"].isna().sum(),
        len(merged),
    )

    merged.to_parquet(factors_path, index=False)
    log.info("wrote %s (%.1f KB)", factors_path, factors_path.stat().st_size / 1024)


if __name__ == "__main__":
    main()
