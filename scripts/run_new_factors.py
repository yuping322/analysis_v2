"""并行计算 11 个新增因子（最近 3 个月）"""

import logging
import time

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.factors import FactorRegistry

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

FACTOR_NAMES = [
    "boll_pct_b",
    "reversal_1y",
    "reversal_2y",
    "AQI",
    "DEPI",
    "TATA",
    "M_SCORE",
    "altman_z",
    "bab",
    "sue",
    "pc_1",
]

END_DATE = "2026-06-26"
START_DATE = "2026-04-01"


def get_symbols(max_stocks: int = 500) -> list[str]:
    import random

    random.seed(42)
    con = duckdb.connect(":memory:")
    r = con.execute(f"""
        SELECT DISTINCT symbol
        FROM read_parquet('data_cache/market_data/daily/stock_daily/date={END_DATE}/*.parquet', hive_partitioning=false)
    """).fetchall()
    con.close()
    all_symbols = [x[0] for x in r]
    random.shuffle(all_symbols)
    return all_symbols[:max_stocks]


# Financial factors produce quarterly dates - use wider range
FINANCIAL_FACTORS = {"AQI", "DEPI", "TATA", "M_SCORE", "altman_z", "sue"}
FIN_START_DATE = "2025-01-01"


def compute_one_factor(name: str, symbols: list[str]) -> dict:
    t0 = time.perf_counter()
    try:
        factor = FactorRegistry.get(name)
        if factor is None:
            return {
                "name": name,
                "status": "factor_not_found",
                "elapsed": 0,
                "rows": 0,
                "cols": 0,
            }
        if name in FINANCIAL_FACTORS:
            df = factor.compute_batch(
                symbols, end_date=END_DATE, start_date=FIN_START_DATE
            )
        else:
            df = factor.compute_batch(symbols, end_date=END_DATE, start_date=START_DATE)
        elapsed = time.perf_counter() - t0
        if df is None or df.empty:
            return {
                "name": name,
                "status": "empty",
                "elapsed": round(elapsed, 2),
                "rows": 0,
                "cols": 0,
            }
        # handle single-level index (some factors return DatetimeIndex)
        if isinstance(df.index, pd.DatetimeIndex):
            dates = df.index.nunique()
            stocks = df.shape[1]
        else:
            try:
                dates = df.index.get_level_values(0).nunique()
                stocks = df.index.get_level_values(1).nunique()
            except (IndexError, KeyError):
                dates = df.shape[0]
                stocks = df.shape[1] if df.ndim > 1 else 1
        vals = df.select_dtypes(include=[np.number])
        if vals.empty:
            return {
                "name": name,
                "status": "no_numeric_data",
                "elapsed": round(elapsed, 2),
                "rows": len(df),
                "cols": df.shape[1],
                "dates": dates,
                "stocks": stocks,
            }
        stacked = vals.stack()
        return {
            "name": name,
            "status": "ok",
            "elapsed": round(elapsed, 2),
            "rows": len(df),
            "cols": df.shape[1],
            "dates": dates,
            "stocks": stocks,
            "mean": float(stacked.mean()),
            "std": float(stacked.std()),
            "p1": float(stacked.quantile(0.01)),
            "p50": float(stacked.quantile(0.50)),
            "p99": float(stacked.quantile(0.99)),
            "nan_pct": float(vals.isna().sum().sum() / vals.size * 100),
        }
    except Exception as e:
        import traceback

        tb = traceback.format_exc()
        elapsed = time.perf_counter() - t0
        logger.error("Factor %s failed after %.1fs:\n%s", name, elapsed, tb)
        return {
            "name": name,
            "status": f"error: {e}",
            "elapsed": round(elapsed, 2),
            "rows": 0,
            "cols": 0,
        }


def main():
    logger.info("获取股票池...")
    symbols = get_symbols(max_stocks=100)  # smaller set for debugging
    logger.info("股票数量: %d, 样本: %s", len(symbols), symbols[:3])

    logger.info(
        "并行计算 %d 个因子 (serial mode avoids thread issues)...", len(FACTOR_NAMES)
    )
    t_start = time.perf_counter()

    results = []
    for name in FACTOR_NAMES:
        r = compute_one_factor(name, symbols)
        results.append(r)
        logger.info("  [%-3.1fs] %-15s %s", r["elapsed"], r["name"], r["status"])

    total = time.perf_counter() - t_start
    logger.info("总计耗时: %.1fs", total)

    # Summary table
    print("\n" + "=" * 100)
    print(
        f"{'因子':<18} {'状态':<12} {'耗时(s)':<8} {'日期':<6} {'股票':<6} {'均值':<8} {'标准差':<8} {'P1':<8} {'P50':<8} {'P99':<8} {'NaN%':<8}"
    )
    print("-" * 100)
    for r in sorted(results, key=lambda x: x["name"]):
        if r["status"] == "ok":
            print(
                f"{r['name']:<18} {r['status']:<12} {r['elapsed']:<8} {r['dates']:<6} {r['stocks']:<6} {r['mean']:<8.4f} {r['std']:<8.4f} {r['p1']:<8.4f} {r['p50']:<8.4f} {r['p99']:<8.4f} {r['nan_pct']:<7.1f}%"
            )
        else:
            print(
                f"{r['name']:<18} {r['status']:<12} {r['elapsed']:<8} {'-':<6} {'-':<6} {'-':<8} {'-':<8} {'-':<8} {'-':<8} {'-':<8} {'-':<8}"
            )

    # Save to CSV
    df_out = pd.DataFrame(results)
    df_out.to_csv("output/new_factors_summary.csv", index=False)
    logger.info("结果已保存到 output/new_factors_summary.csv")


if __name__ == "__main__":
    main()
