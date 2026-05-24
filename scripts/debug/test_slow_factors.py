"""测试慢因子 - 使用 500 只股票"""

import time
import logging
import os
from dataclasses import dataclass

import pandas as pd

from analysis_v2.factors import FactorRegistry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class FactorTiming:
    name: str
    elapsed: float
    category: str


def load_ohlcv(symbols, date, data_dir):
    import duckdb

    lookback = 300
    min_date = pd.Timestamp(date) - pd.Timedelta(days=int(lookback * 1.5))
    load_start = min_date.strftime("%Y-%m-%d")

    stock_daily_path = os.path.join(data_dir, "daily", "stock_daily")
    parquet_glob = f"{stock_daily_path}/**/data.parquet"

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
        df = con.execute(query).fetchdf()
        return df
    finally:
        con.close()


def main():
    date = "2021-01-04"
    data_dir = "/Users/yuping/Downloads/git/analysis_v2/data_cache/market_data"

    # 获取 symbols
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
            LIMIT 500
        """).fetchdf()
        symbols = df["symbol"].tolist()
    finally:
        con.close()

    logger.info("Using %d symbols", len(symbols))

    logger.info("Loading OHLCV data...")
    daily = load_ohlcv(symbols, date, data_dir)
    logger.info("Loaded %d rows", len(daily))

    # 只测 individual factors 中最慢的几个
    slow_factors = [
        "beta", "mom_1y", "raw_beta", "rate_beta", "gold_beta",
        "momentum", "clo_5d_60d", "close_max_div_min_1m",
        "return_max_1m", "ln_volume_mean_1m", "shibor_beta"
    ]

    timings = []
    for name in slow_factors:
        try:
            t0 = time.perf_counter()
            FactorRegistry.compute_batch(name, symbols, end_date=date)
            elapsed = time.perf_counter() - t0
            f = FactorRegistry.get(name)
            cat = f.category if f else "unknown"
            timings.append(FactorTiming(name=name, elapsed=elapsed, category=cat))
            logger.info("Factor %s: %.2fs", name, elapsed)
        except Exception as e:
            logger.error("Factor %s failed: %s", name, e)

    print()
    print("=" * 70)
    print("SLOW FACTORS TEST (500 symbols, 2021-01-04)")
    print("=" * 70)
    print(f"{'Rank':<5} {'Factor':<25} {'Category':<15} {'Time(s)':<10}")
    print("-" * 70)
    for i, t in enumerate(sorted(timings, key=lambda x: -x.elapsed), 1):
        print(f"{i:<5} {t.name:<25} {t.category:<15} {t.elapsed:<10.2f}")


if __name__ == "__main__":
    main()