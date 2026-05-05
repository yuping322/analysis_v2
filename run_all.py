"""全量因子计算入口脚本

Usage:
    python run_all.py                          # 默认计算 2024-06-03
    python run_all.py --date 2024-06-03        # 指定日期
    python run_all.py --hot-update             # 热更新模式
"""
import argparse
import logging
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logging.getLogger("duckdb").setLevel(logging.WARNING)

from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.runner import compute_factors
from analysis_v2.data.abstract_data_source import DataSourceContext

parser = argparse.ArgumentParser()
parser.add_argument("--date", default="2024-06-03")
parser.add_argument("--hot-update", action="store_true")
args = parser.parse_args()

init_data_source("data_cache/market_data")

import duckdb
con = duckdb.connect()
rows = con.execute(
    "SELECT symbol FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet') "
    f"WHERE date = '{args.date}' GROUP BY symbol ORDER BY symbol"
).fetchall()
con.close()

symbols = [r[0] for r in rows]
print(f"Total symbols: {len(symbols)}")

t0 = time.time()
result = compute_factors(args.date, symbols, force=True, hot_update=args.hot_update)
t1 = time.time()

elapsed = t1 - t0
meta = result.get("meta", {})
print(f"\n{'='*60}")
print(f"Time: {elapsed/60:.1f} min")
print(f"Status: {result['status']}")
print(f"Symbols: {meta.get('symbol_count', '?')}")
print(f"Factors: {meta.get('factor_count', '?')}")
print(f"Raw cols: {meta.get('raw_data_columns', '?')}")
print(f"File: {Path('data_cache/factors/2024/2024-06-03/factors.parquet')}")
print(f"{'='*60}")
