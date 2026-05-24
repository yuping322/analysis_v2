"""找出所有耗时超过 1 秒的因子"""

import time
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import pandas as pd

from analysis_v2.factor_batch.batch_engine import _BATCH_GROUPS
from analysis_v2.factor_batch.config import classify_factors
from analysis_v2.factors import FactorRegistry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class FactorTiming:
    name: str
    elapsed: float
    category: str


def main():
    date = "2021-01-04"
    data_dir = "/Users/yuping/Downloads/git/analysis_v2/data_cache/market_data"

    import duckdb
    stock_daily_path = os.path.join(data_dir, "daily", "stock_daily")
    parquet_glob = f"{stock_daily_path}/**/data.parquet"

    con = duckdb.connect(":memory:")
    try:
        df = con.execute(f"""
            SELECT DISTINCT symbol
            FROM read_parquet('{parquet_glob}', hive_partitioning=true)
            WHERE date = '{date}'
              AND (symbol LIKE '%.SZ' OR symbol LIKE '%.SH')
            LIMIT 600
        """).fetchdf()
        symbols = df["symbol"].tolist()
    finally:
        con.close()

    symbols = symbols[:500]
    logger.info("Using %d symbols", len(symbols))

    lookback = 300
    min_date = pd.Timestamp(date) - pd.Timedelta(days=int(lookback * 1.5))
    load_start = min_date.strftime("%Y-%m-%d")

    con = duckdb.connect(":memory:")
    try:
        symbol_list_lower = ", ".join(repr(s.lower()) for s in symbols)
        query = f"""
            SELECT date, symbol, open, high, low, close, amount, volume
            FROM read_parquet('{parquet_glob}', hive_partitioning=true)
            WHERE LOWER(symbol) IN ({symbol_list_lower})
              AND date BETWEEN '{load_start}' AND '{date}'
            ORDER BY symbol, date
        """
        daily = con.execute(query).fetchdf()
    finally:
        con.close()

    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col in daily.columns:
            daily[col] = pd.to_numeric(daily[col], errors="coerce")
    if "date" in daily.columns:
        daily["date"] = pd.to_datetime(daily["date"], errors="coerce")

    logger.info("Loaded %d rows", len(daily))

    all_factors = FactorRegistry.list_factors()
    batch_factors, file_groups = classify_factors(all_factors)
    individual_factors = [f for flist in file_groups.values() for f in flist]

    timings = []

    for group_name, (func, available) in _BATCH_GROUPS.items():
        t0 = time.perf_counter()
        try:
            group_result = func(daily)
            elapsed = time.perf_counter() - t0
            computed = [c for c in available if c in group_result.columns]
            per_factor = elapsed / max(len(computed), 1)
            for f in computed:
                timings.append(FactorTiming(name=f, elapsed=per_factor, category=group_name))
        except Exception as e:
            logger.warning("Group %s failed: %s", group_name, e)

    def compute_one(name):
        t0 = time.perf_counter()
        category = "unknown"
        try:
            f = FactorRegistry.get(name)
            category = f.category if f else "unknown"
            FactorRegistry.compute_batch(name, symbols, end_date=date)
            elapsed = time.perf_counter() - t0
        except Exception:
            elapsed = time.perf_counter() - t0
        return FactorTiming(name=name, elapsed=elapsed, category=category)

    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(compute_one, f): f for f in individual_factors}
        done = 0
        for future in as_completed(futures):
            done += 1
            if done % 100 == 0:
                logger.info("  %d/%d done", done, len(futures))
            timings.append(future.result())

    sorted_timings = sorted(timings, key=lambda x: -x.elapsed)
    total_time = sum(t.elapsed for t in sorted_timings)

    print()
    print("=" * 90)
    print("FACTORS TAKING > 1 SECOND (%d factors)" % len([t for t in sorted_timings if t.elapsed > 1.0]))
    print("=" * 90)
    print(f"{'Rank':<6}{'Factor':<45}{'Category':<20}{'Time':>10}  {'Pct':>7}")
    print("-" * 90)
    for i, t in enumerate([t for t in sorted_timings if t.elapsed > 1.0], 1):
        pct = t.elapsed / total_time * 100
        print(f"{i:<6}{t.name:<45}{t.category:<20}{t.elapsed:>10.2f}  {pct:>6.1f}%")

    print()
    print("=" * 90)
    print("FACTORS TAKING > 0.1 SECOND (%d factors)" % len([t for t in sorted_timings if t.elapsed > 0.1]))
    print("=" * 90)
    print(f"{'Rank':<6}{'Factor':<45}{'Category':<20}{'Time':>10}  {'Pct':>7}")
    print("-" * 90)
    for i, t in enumerate([t for t in sorted_timings if t.elapsed > 0.1][:50], 1):
        pct = t.elapsed / total_time * 100
        print(f"{i:<6}{t.name:<45}{t.category:<20}{t.elapsed:>10.2f}  {pct:>6.1f}%")


if __name__ == "__main__":
    main()