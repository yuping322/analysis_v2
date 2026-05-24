"""单日因子计算耗时分析

运行 2021 年某天的因子计算，统计耗时最长的 50 个因子。
"""

import time
import logging
from collections import defaultdict

import pandas as pd

from analysis_v2.factor_batch.batch_engine import (
    compute_batch_factors,
    _BATCH_GROUPS,
    _BatchCollector,
    _get_group_labels,
)
from analysis_v2.factor_batch.config import classify_factors
from analysis_v2.factor_batch.data_normalize import normalize_ohlcv
from analysis_v2.factors import FactorRegistry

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


def run_batch_group_timing(
    daily: pd.DataFrame, requested: set[str]
) -> dict[str, tuple[float, list[str]]]:
    """按 group 计时执行 batch 因子，返回 {group_name: (elapsed, factors)}。"""
    timings = {}
    collector = _BatchCollector(daily[["date", "symbol"]])

    resolved: set[str] = set(requested)
    _alias_map_rev = {v: k for k, v in _get_alias_map().items()}
    for name in requested:
        if name in _alias_map_rev:
            resolved.add(_alias_map_rev[name])

    for group_name, (func, available) in _BATCH_GROUPS.items():
        needed = [c for c in available if c in resolved]
        if not needed:
            continue

        t0 = time.perf_counter()
        try:
            group_result = func(daily)
        except Exception as e:
            logger.warning("Group %s failed: %s", group_name, e)
            timings[group_name] = (time.perf_counter() - t0, [])
            continue

        elapsed = time.perf_counter() - t0
        computed_factors = [c for c in needed if c in group_result.columns]
        timings[group_name] = (elapsed, computed_factors)

        for col in computed_factors:
            collector[col] = group_result[col]

    return timings, collector


def _get_alias_map() -> dict[str, str]:
    """获取别名映射表（从 batch_engine 复制）。"""
    from analysis_v2.factor_batch.batch_engine import _ALIAS_MAP
    return _ALIAS_MAP


def run_individual_factor_timing(
    symbols: list[str], date: str, factors: list[str]
) -> dict[str, float]:
    """逐个因子计时执行 individual 因子，返回 {factor_name: elapsed}。"""
    timings = {}

    def compute_one(name: str) -> tuple[str, float]:
        t0 = time.perf_counter()
        try:
            FactorRegistry.compute_batch(name, symbols, end_date=date)
            elapsed = time.perf_counter() - t0
            return name, elapsed
        except Exception as e:
            logger.error("Factor %s failed: %s", name, e)
            return name, time.perf_counter() - t0

    for name in factors:
        _, elapsed = compute_one(name)
        timings[name] = elapsed
        logger.info("  individual factor '%s' took %.2fs", name, elapsed)

    return timings


def main():
    date = "2021-01-04"
    data_dir = "/Users/yuping/Downloads/git/analysis_v2/data_cache/market_data"
    output_dir = "/Users/yuping/Downloads/git/analysis_v2/data_cache/factors"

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
    logger.info("Using %d symbols: %s", len(symbols), symbols[:5])
    logger.info("Using %d symbols", len(symbols))

    logger.info("Loading OHLCV data for %s...", date)
    daily = load_ohlcv_single_date(symbols, date, data_dir)
    if daily.empty:
        logger.error("No OHLCV data loaded")
        return
    daily = normalize_ohlcv(daily)
    logger.info("Loaded %d rows, %d symbols", len(daily), daily["symbol"].nunique())

    all_factors = FactorRegistry.list_factors()
    batch_factors, file_groups = classify_factors(all_factors)

    all_timings: dict[str, float] = {}

    logger.info("=" * 60)
    logger.info("Phase 1: Batch factors (by group)")
    logger.info("=" * 60)

    group_timings, _ = run_batch_group_timing(daily, set(batch_factors))
    for group_name, (elapsed, factors) in sorted(group_timings.items(), key=lambda x: -x[1][0]):
        logger.info("Group '%s': %.2fs (%d factors: %s)", group_name, elapsed, len(factors), factors[:5])
        for f in factors:
            all_timings[f"batch_{f}"] = elapsed / max(len(factors), 1)

    logger.info("=" * 60)
    logger.info("Phase 2: Individual factors")
    logger.info("=" * 60)

    individual_factors = [f for flist in file_groups.values() for f in flist]
    logger.info("Computing %d individual factors...", len(individual_factors))

    factor_timings = run_individual_factor_timing(symbols, date, individual_factors)
    all_timings.update(factor_timings)

    sorted_timings = sorted(all_timings.items(), key=lambda x: -x[1])[:50]

    logger.info("=" * 60)
    logger.info("TOP 50 SLOWEST FACTORS (by estimated time)")
    logger.info("=" * 60)
    for i, (name, elapsed) in enumerate(sorted_timings, 1):
        logger.info("%2d. %-40s %.2fs", i, name, elapsed)

    return sorted_timings


if __name__ == "__main__":
    main()