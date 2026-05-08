"""
Optimized batch factor recompute using a DuckDB-glob data source
(avoids SessionDataSource preload AND StorageDataSource per-symbol reads).

Strategy:
  FactorComputer._compute_batch_factors calls ds.get_stock_daily() internally.
  We replace get_stock_daily with a single DuckDB glob query that reads all
  symbols at once (~20s for 5000 symbols × 550 days).
  Other methods (valuation, industry) proxy through to StorageDataSource.
"""
import sys
import logging
import time
from typing import List, Optional

sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logging.getLogger('analysis_v2').setLevel(logging.WARNING)

import duckdb
import pandas as pd
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.cache import FactorStore
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS

DAILY_COLS = ["symbol", "date", "open", "high", "low", "close", "volume", "amount", "turnover_rate", "adjust"]


class FastDailySource:
    """Thin wrapper: replaces get_stock_daily with a single DuckDB glob query,
    proxies everything else to the underlying StorageDataSource."""

    def __init__(self, base_ds):
        self._ds = base_ds
        self._base_dir = str(
            base_ds._manager.base_dir
            if hasattr(base_ds, "_manager") and hasattr(base_ds._manager, "base_dir")
            else CACHE_DIR / "market_data"
        )

    def get_stock_daily(
        self,
        symbol,
        start_date=None,
        end_date=None,
        count=None,
        adjust="qfq",
    ):
        single = isinstance(symbol, str)
        syms = [symbol] if single else symbol

        base = f"{self._base_dir}/daily/stock_daily"
        sym_filter = ", ".join(f"'{s}'" for s in syms)
        end = end_date or "2099-12-31"
        start = start_date or "1900-01-01"
        cols = ", ".join(DAILY_COLS)

        con = duckdb.connect()
        try:
            sql = (
                f"SELECT {cols} FROM '{base}/date=*/data.parquet'"
                f" WHERE symbol IN ({sym_filter})"
                f"   AND date >= '{start}'::DATE AND date <= '{end}'::DATE"
            )
            if adjust:
                sql += f" AND adjust = '{adjust}'"
            sql += " ORDER BY symbol, date"
            df = con.execute(sql).fetchdf()
        except Exception:
            # Fallback: old format without adjust column
            try:
                sql = (
                    f"SELECT symbol, date, open, high, low, close, volume, amount"
                    f" FROM '{base}/date=*/data.parquet'"
                    f" WHERE symbol IN ({sym_filter})"
                    f"   AND date >= '{start}'::DATE AND date <= '{end}'::DATE"
                    f" ORDER BY symbol, date"
                )
                df = con.execute(sql).fetchdf()
            except Exception as e:
                logging.getLogger(__name__).error("FastDailySource query failed: %s", e)
                return self._ds.get_stock_daily(
                    symbol, start_date=start_date, end_date=end_date, count=count, adjust=adjust
                )
        finally:
            con.close()

        if df.empty:
            return pd.DataFrame()

        if count and len(df) > count:
            df = df.tail(count)

        if single:
            return df[df["symbol"] == syms[0]].reset_index(drop=True)
        return df

    def __getattr__(self, name):
        return getattr(self._ds, name)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Only process first date")
    parser.add_argument("--start-date", default="2026-01-05")
    parser.add_argument("--end-date", default="2026-04-29")
    args = parser.parse_args()

    # 1. Get dates from parquet
    con = duckdb.connect()
    dates = [
        r[0]
        for r in con.execute(
            "SELECT DISTINCT date::VARCHAR FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet'"
            f" WHERE date >= '{args.start_date}'::DATE AND date <= '{args.end_date}'::DATE ORDER BY date"
        ).fetchall()
    ]
    con.close()
    if args.test:
        dates = dates[:1]
    print(f"Dates to process: {len(dates)}  (test={args.test})")

    batch_factor_list = list(_BATCH_COMPUTABLE_FACTORS)
    print(f"Batch factors: {len(batch_factor_list)}")

    store = FactorStore(CACHE_DIR / "factors")

    # 2. Set up StorageDataSource, wrap with FastDailySource
    init_data_source("data_cache/market_data")
    base_ds = DataSourceContext.get_data_source()
    fast_ds = FastDailySource(base_ds)
    DataSourceContext.set_data_source(fast_ds)

    t0 = time.time()
    error_dates = []
    factor_counts = []

    for i, date in enumerate(dates):
        date_t0 = time.time()
        try:
            # 3. Get symbols for this date
            con = duckdb.connect()
            syms = [
                r[0]
                for r in con.execute(
                    f"SELECT DISTINCT symbol FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet'"
                    f" WHERE date = '{date}'::DATE ORDER BY symbol"
                ).fetchall()
            ]
            con.close()

            if not syms:
                print(f"  [{i+1}/{len(dates)}] {date}: no symbols, skipping")
                continue

            # 4. Compute batch factors
            computer = FactorComputer(factor_names=batch_factor_list)
            result = computer.compute(date, syms)

            # 5. Save to cache
            if result.df.empty:
                print(f"  [{i+1}/{len(dates)}] {date}: empty ({len(syms)} syms, {time.time()-date_t0:.0f}s)")
            else:
                n_batch = sum(1 for c in batch_factor_list if c in result.df.columns)
                factor_counts.append(n_batch)
                meta = {
                    "factor_count": len([c for c in result.df.columns if c not in ("date", "symbol")]),
                    "recomputed_batch": True,
                }
                merged_df, _ = store.merge_and_write(
                    date, result.df, meta=meta, force=False,
                    on=["date", "symbol"], preserve_old=["date", "symbol"],
                )
                elapsed = time.time() - date_t0
                print(f"  [{i+1}/{len(dates)}] {date}: {result.df.shape}, "
                      f"batch_cols={n_batch}, "
                      f"merged_rows={len(merged_df)}, {elapsed:.0f}s")
        except Exception as e:
            elapsed = time.time() - date_t0
            print(f"  [{i+1}/{len(dates)}] {date}: ERROR - {e} ({elapsed:.0f}s)")
            error_dates.append((date, str(e)))
            import traceback
            traceback.print_exc()

    total = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Total dates processed: {len(dates)}")
    print(f"Total time: {total:.0f}s ({total/60:.1f}min)")
    if error_dates:
        print(f"Dates with errors: {len(error_dates)}")
        for d, e in error_dates:
            print(f"  {d}: {e}")
    else:
        print("Dates with errors: 0")
    if factor_counts:
        print(f"Mean factors per date: {sum(factor_counts) / len(factor_counts):.1f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
