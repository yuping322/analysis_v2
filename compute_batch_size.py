"""完整重算 batch + size-derived 因子 + 与商业源对比"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logging.getLogger('analysis_v2').setLevel(logging.WARNING)
logging.getLogger('duckdb').setLevel(logging.ERROR)

import pandas as pd
import numpy as np

t0 = time.time()
from analysis_v2.factor_compute.runner import get_commercial_symbols
all_syms = get_commercial_symbols()
print(f"股票: {len(all_syms)}")

from analysis_v2.factor_compute.data import init_data_source
base_ds = init_data_source("data_cache/market_data")

from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
session = SessionDataSource(base_ds, all_syms, end_date="2026-04-29")
DataSourceContext.set_data_source(session)

from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS, _SIZE_DERIVED_FACTORS
from analysis_v2.factor_compute.config import POSTPROCESS
from analysis_v2.factors.base import FactorRegistry

all_factors = []
for f in FactorRegistry.list_factors():
    try:
        inst = FactorRegistry.get(f)
        if inst and inst.category != "intraday" and not f.startswith('alpha') and not f.startswith('ai_') and not f.startswith('qlib_alpha'):
            all_factors.append(f)
    except:
        continue

# 只算 batch + size-derived (fast path)
factors = [f for f in all_factors if f in _BATCH_COMPUTABLE_FACTORS or f in _SIZE_DERIVED_FACTORS]
print(f"Batch+Size 因子: {len(factors)}")

try:
    computer = FactorComputer(factor_names=factors, postprocess=POSTPROCESS)
    result = computer.compute("2026-04-29", all_syms)
    df = result.df
finally:
    DataSourceContext.set_data_source(base_ds)

print(f"结果: {len(df)} 行 x {len(df.columns)} 列")
print(f"错误: {len(result.errors)}")

# 合并 raw data
from analysis_v2.factor_compute.raw_formatter import format_raw_data
raw_df = format_raw_data("2026-04-29", all_syms)
if not raw_df.empty:
    df = df.merge(raw_df, on=["date", "symbol"], how="left")

# 写入
from analysis_v2.core.cache import FactorStore
store = FactorStore('data_cache/factors')
combined, path = store.merge_and_write("2026-04-29", df, force=True,
    on=["date", "symbol"], preserve_old=["date", "symbol"],
    meta={"date": "2026-04-29", "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
print(f"写入: {path}")

# === 与商业源对比 ===
own = pd.read_parquet(path)
print(f"\n写入后: {len(own)} 行 x {len([c for c in own.columns if c not in ('date','symbol')])} 因子")
print(f"全空因子: {(own.notna().sum() == 0).sum() - 2}")

comm = pd.read_csv('data_cache/ml_data/factors/2026/factors_20260429.csv')
comm['symbol'] = comm['instrument'].str.replace('.XSHE', '.SZ').str.replace('.XSHG', '.SH')
common = list(set(own['symbol']) & set(comm['symbol']))
c_s = comm.set_index('symbol').loc[common]
o_s = own.set_index('symbol').loc[common]

print("\n=== 商业源对比 ===")
compare = ['cube_of_size', 'non_linear_size', 'market_cap', 'circulating_market_cap',
           'natural_log_of_market_cap', 'size', 'sales_to_price_ratio', 'beta']
for col in compare:
    if col not in own.columns or col not in comm.columns:
        continue
    cv = c_s[col].astype(float); ov = o_s[col].astype(float)
    m = cv.notna() & ov.notna()
    if m.sum() < 3:
        continue
    r = cv[m].corr(ov[m])
    d = (cv[m]-ov[m]).abs().mean()
    print(f"  {col:<30s}: ρ={r:.4f} mean|Δ|={d:.4f} pairs={m.sum()}")

print(f"\n总耗时: {time.time()-t0:.1f}s")
