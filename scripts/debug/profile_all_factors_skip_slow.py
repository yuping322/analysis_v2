"""全量因子计算 - 跳过极慢因子

跳过 rate_beta, gold_beta, mom_1y, raw_beta, momentum, ln_volume_mean_1m,
close_max_div_min_1m, clo_5d_60d, return_max_1m, beta
"""

import time
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import pandas as pd

from analysis_v2.factor_batch.batch_engine import _BATCH_GROUPS, _BatchCollector
from analysis_v2.factor_batch.config import classify_factors
from analysis_v2.factors import FactorRegistry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

SLOW_FACTORS = {
    "rate_beta", "gold_beta", "mom_1y", "raw_beta", "momentum",
    "ln_volume_mean_1m", "close_max_div_min_1m", "clo_5d_60d",
    "return_max_1m", "beta",
}


@dataclass
class FactorTiming:
    name: str
    elapsed: float
    category: str
    path: str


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


def normalize_ohlcv(daily):
    df = daily.copy()
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def run_batch_factors(daily):
    timings = []
    for group_name, (func, available) in _BATCH_GROUPS.items():
        t0 = time.perf_counter()
        try:
            group_result = func(daily)
            elapsed = time.perf_counter() - t0
            computed = [c for c in available if c in group_result.columns]
            per_factor = elapsed / max(len(computed), 1)
            for f in computed:
                if f not in SLOW_FACTORS:
                    timings.append(FactorTiming(name=f, elapsed=per_factor, category=group_name, path="batch"))
        except Exception as e:
            logger.warning("Group '%s' failed: %s", group_name, e)
    return timings


def run_individual_factors(symbols, date, factors, max_workers=8):
    timings = []
    _lock = __import__("threading").Lock()

    def compute_one(name):
        t0 = time.perf_counter()
        category = "unknown"
        try:
            f = FactorRegistry.get(name)
            category = f.category if f else "unknown"
            FactorRegistry.compute_batch(name, symbols, end_date=date)
            elapsed = time.perf_counter() - t0
        except Exception as e:
            elapsed = time.perf_counter() - t0
            logger.debug("Factor '%s' failed: %s", name, e)
        return FactorTiming(name=name, elapsed=elapsed, category=category, path="individual")

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(compute_one, f): f for f in factors}
        done = 0
        total = len(futures)
        for future in as_completed(futures):
            done += 1
            result = future.result()
            timings.append(result)
            if done % 100 == 0 or done == total:
                logger.info("  Individual factors: %d/%d done", done, total)

    return timings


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
            LIMIT 1000
        """).fetchdf()
        symbols = df["symbol"].tolist()
    finally:
        con.close()

    symbols = symbols[:500]  # 用 500 只股票
    logger.info("Using %d symbols", len(symbols))

    # 加载数据
    logger.info("Loading OHLCV data...")
    daily = load_ohlcv(symbols, date, data_dir)
    daily = normalize_ohlcv(daily)
    logger.info("Loaded %d rows", len(daily))

    # 获取因子列表，排除慢因子
    all_factors = FactorRegistry.list_factors()
    batch_factors, file_groups = classify_factors(all_factors)
    individual_factors = [f for flist in file_groups.values() for f in flist]

    # 过滤掉慢因子
    batch_factors = [f for f in batch_factors if f not in SLOW_FACTORS]
    individual_factors = [f for f in individual_factors if f not in SLOW_FACTORS]

    logger.info("Total factors to compute: %d (batch: %d, individual: %d)",
                len(batch_factors) + len(individual_factors),
                len(batch_factors), len(individual_factors))
    logger.info("Skipping %d slow factors: %s", len(SLOW_FACTORS), SLOW_FACTORS)

    all_timings = []

    # Batch factors
    logger.info("=" * 60)
    logger.info("Phase 1: Batch factors (%d factors)", len(batch_factors))
    logger.info("=" * 60)
    t0 = time.perf_counter()
    batch_timings = run_batch_factors(daily)
    batch_total = time.perf_counter() - t0
    all_timings.extend(batch_timings)
    logger.info("Batch factors done: %d factors, %.1fs", len(batch_timings), batch_total)

    # Individual factors
    logger.info("=" * 60)
    logger.info("Phase 2: Individual factors (%d factors)", len(individual_factors))
    logger.info("=" * 60)
    t0 = time.perf_counter()
    individual_timings = run_individual_factors(symbols, date, individual_factors)
    ind_total = time.perf_counter() - t0
    all_timings.extend(individual_timings)
    logger.info("Individual factors done: %d factors, %.1fs", len(individual_timings), ind_total)

    # 排序并输出 Top 50
    sorted_timings = sorted(all_timings, key=lambda x: -x.elapsed)[:50]

    total_time = sum(t.elapsed for t in all_timings)

    logger.info("=" * 70)
    logger.info("TOP 50 SLOWEST FACTORS (excluding known slow ones)", )
    logger.info("Total: %.1fs for %d factors", total_time, len(all_timings))
    logger.info("=" * 70)
    logger.info("%-5s %-35s %-15s %-10s %s", "Rank", "Factor", "Category", "Path", "Time(s)")
    logger.info("-" * 70)
    for i, t in enumerate(sorted_timings, 1):
        logger.info("%-5d %-35s %-15s %-10s %.2f", i, t.name, t.category, t.path, t.elapsed)

    # 按 category 汇总
    logger.info("=" * 70)
    logger.info("SUMMARY BY CATEGORY")
    logger.info("-" * 70)
    cat_totals = {}
    for t in all_timings:
        cat_totals[t.category] = cat_totals.get(t.category, 0) + t.elapsed
    for cat, total in sorted(cat_totals.items(), key=lambda x: -x[1]):
        count = sum(1 for t in all_timings if t.category == cat)
        logger.info("  %-20s: %.1fs (%d factors)", cat, total, count)

    logger.info("=" * 70)
    logger.info("SUMMARY")
    logger.info("-" * 70)
    batch_total_time = sum(t.elapsed for t in all_timings if t.path == "batch")
    ind_total_time = sum(t.elapsed for t in all_timings if t.path == "individual")
    logger.info("Batch factors:       %.1fs (%d factors)", batch_total_time, len(batch_timings))
    logger.info("Individual factors:  %.1fs (%d factors)", ind_total_time, len(individual_timings))
    logger.info("Total:              %.1fs (%d factors)", total_time, len(all_timings))
    logger.info("Skipped factors:    %d", len(SLOW_FACTORS))


if __name__ == "__main__":
    main()