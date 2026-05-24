"""单日因子计算耗时分析 - Batch Groups Only

运行 2021 年某天的 batch 因子计算，统计每个 group 的耗时。
"""

import time
import logging

import pandas as pd

from analysis_v2.factor_batch.batch_engine import (
    _BATCH_GROUPS,
    _BatchCollector,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


def load_ohlcv_single_date(symbols: list[str], date: str, data_dir: str) -> pd.DataFrame:
    """加载单日 OHLCV 数据（向前回溯 lookback_days）。"""
    import glob
    import os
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


def normalize_ohlcv(daily: pd.DataFrame) -> pd.DataFrame:
    """标准化 OHLCV 列名和类型。"""
    df = daily.copy()
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def run_batch_groups_timing(daily: pd.DataFrame) -> list[tuple[str, float, int]]:
    """按 group 计时执行 batch 因子，返回 [(group_name, elapsed, n_factors)]。"""
    timings = []

    for group_name, (func, available) in _BATCH_GROUPS.items():
        t0 = time.perf_counter()
        try:
            group_result = func(daily)
            elapsed = time.perf_counter() - t0
            n_factors = len([c for c in available if c in group_result.columns])
            timings.append((group_name, elapsed, n_factors))
            logger.info("Group '%s': %.2fs (%d factors)", group_name, elapsed, n_factors)
        except Exception as e:
            elapsed = time.perf_counter() - t0
            logger.warning("Group '%s' FAILED in %.2fs: %s", group_name, elapsed, e)
            timings.append((group_name, elapsed, 0))

    return timings


def main():
    date = "2021-01-04"
    data_dir = "/Users/yuping/Downloads/git/analysis_v2/data_cache/market_data"

    logger.info("Loading symbols via DuckDB...")
    import glob
    import os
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

    if not symbols:
        logger.error("No symbols found")
        return

    symbols = symbols[:100]
    logger.info("Using %d symbols", len(symbols))

    logger.info("Loading OHLCV data for %s...", date)
    daily = load_ohlcv_single_date(symbols, date, data_dir)
    if daily.empty:
        logger.error("No OHLCV data loaded")
        return
    daily = normalize_ohlcv(daily)
    logger.info("Loaded %d rows, %d symbols", len(daily), daily["symbol"].nunique())

    logger.info("=" * 60)
    logger.info("Running batch groups...")
    logger.info("=" * 60)

    group_timings = run_batch_groups_timing(daily)

    sorted_timings = sorted(group_timings, key=lambda x: -x[1])

    total_time = sum(t for _, t, _ in sorted_timings)

    logger.info("=" * 60)
    logger.info("BATCH GROUPS RANKED BY TIME (total: %.1fs)", total_time)
    logger.info("=" * 60)
    for i, (name, elapsed, n) in enumerate(sorted_timings, 1):
        pct = elapsed / total_time * 100 if total_time > 0 else 0
        logger.info("%2d. %-25s %6.1fs (%3d factors) %5.1f%%", i, name, elapsed, n, pct)


if __name__ == "__main__":
    main()