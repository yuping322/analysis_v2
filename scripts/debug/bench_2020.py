"""2020全年因子计算 - 每日一批，时间分析

输出到 data_cache/factors/2020/YYYY-MM-DD/
只写入 2020 年的日期。
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

from analysis_v2.core.logging_config import setup_logging
from analysis_v2.core.symbols import resolve_symbol_scope
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.runner import compute_factors

setup_logging(level="INFO")
logger = logging.getLogger(__name__)

DATA_DIR = "data_cache/market_data"
YEAR = "2020"
OUTPUT_YEAR_DIR = Path(f"data_cache/factors/{YEAR}")
OUTPUT_YEAR_DIR.mkdir(parents=True, exist_ok=True)

# 交易日列表（只取2020年）
import duckdb
import pandas as pd

base = str(Path(DATA_DIR) / "daily" / "stock_daily")
con = duckdb.connect()
dates_2020 = con.execute(f"""
    SELECT DISTINCT date
    FROM '{base}/**/*.parquet'
    WHERE date >= '2020-01-01' AND date <= '2020-12-31'
    ORDER BY date
""").fetchall()
dates_2020 = [str(d[0]) for d in dates_2020]
con.close()

print(f"2020 Trading days: {len(dates_2020)}")

# 股票列表
symbols = resolve_symbol_scope("commercial")
print(f"Symbols: {len(symbols)}")

# 初始化数据源
init_data_source(DATA_DIR)

# 先跑1天测试时间
print("\n=== BENCHMARK: first date ===")
t0_total = time.time()

t = time.time()
result = compute_factors(dates_2020[0], symbols, force=True, hot_update=True)
t1 = time.time()

print(f"\nTotal for {dates_2020[0]}: {t1 - t0_total:.1f}s")
print(f"Result: {result}")
print(f"meta: {result.get('meta', {})}")

# 分析时间分布
meta = result.get("meta", {})
print(f"\n  symbol_count: {meta.get('symbol_count')}")
print(f"  factor_count: {meta.get('factor_count')}")
print(f"  raw_data_columns: {meta.get('raw_data_columns')}")
print(f"  date_has_trading_data: {meta.get('date_has_trading_data')}")
print(f"  postprocess: {meta.get('postprocess')}")

# 确认输出到了正确的目录
out_dir = OUTPUT_YEAR_DIR / dates_2020[0]
print(f"\nOutput dir: {out_dir}")
if out_dir.exists():
    files = list(out_dir.glob("*"))
    for f in files:
        size = f.stat().st_size / 1024 / 1024
        print(f"  {f.name}: {size:.1f} MB")
else:
    print("  (not found)")

print(f"\nTotal benchmark time: {time.time() - t0_total:.1f}s")