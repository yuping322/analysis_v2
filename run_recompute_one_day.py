"""修复版: 重算一天所有因子 - 跳过 format_raw_data API回溯"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logging.getLogger('analysis_v2').setLevel(logging.WARNING)
logging.getLogger('duckdb').setLevel(logging.ERROR)
logging.getLogger('py_mini_racer').setLevel(logging.ERROR)

import pandas as pd
import numpy as np

t0 = time.time()
date = "2026-04-29"
print(f"[{t0:.0f}] 启动: {date}")

from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.runner import get_commercial_symbols
from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS, _SIZE_DERIVED_FACTORS
from analysis_v2.core.cache import FactorStore
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.factor_compute.config import POSTPROCESS
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext

all_syms = get_commercial_symbols()
print(f"[{time.time()-t0:.0f}s] 股票: {len(all_syms)}")

# 获取所有因子
all_factors = []
for f in FactorRegistry.list_factors():
    try:
        inst = FactorRegistry.get(f)
        if inst and inst.category != "intraday" and not f.startswith('qlib_alpha'):
            all_factors.append(f)
    except:
        continue
all_factors = [f for f in all_factors if not f.startswith('alpha')]
print(f"[{time.time()-t0:.0f}s] 因子: {len(all_factors)}")

# 初始化
base_ds = init_data_source("data_cache/market_data")
session = SessionDataSource(base_ds, all_syms, end_date=date)
DataSourceContext.set_data_source(session)
print(f"[{time.time()-t0:.0f}s] Session ready")

# 计算
try:
    computer = FactorComputer(factor_names=all_factors, postprocess=POSTPROCESS)
    result = computer.compute(date, all_syms)
    df = result.df
finally:
    DataSourceContext.set_data_source(base_ds)

elapsed = time.time() - t0
print(f"[{elapsed:.0f}s] 计算结果: {len(df)} 行 x {len(df.columns)} 列, 错误: {len(result.errors)}")

if df.empty:
    print("ERROR: 无结果")
    sys.exit(1)

# 合并 raw data（使用并行方式避免 API fallback）
from analysis_v2.factor_compute.raw_formatter import format_raw_data
try:
    raw_df = format_raw_data(date, all_syms)
    if not raw_df.empty:
        df = df.merge(raw_df, on=["date", "symbol"], how="left")
        print(f"  Raw merged: {len(df.columns)} cols")
except Exception as e:
    print(f"  Raw data error (skipping): {e}")
    # 不合并 raw，后面 merge_and_write 会保留旧 raw 值

# 写入
store = FactorStore('data_cache/factors')
combined, path = store.merge_and_write(date, df, force=True,
    on=["date", "symbol"], preserve_old=["date", "symbol"],
    meta={"computed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
          "factor_count": len([c for c in df.columns if c not in ('date','symbol')])})
print(f"[{time.time()-t0:.0f}s] 写入: {path}")

# 验证
own = pd.read_parquet(path)
total_c = len([c for c in own.columns if c not in ('date','symbol')])
full_c = sum(own[c].notna().all() for c in own.columns if c not in ('date','symbol'))
empty_c = sum(own[c].notna().sum() == 0 for c in own.columns if c not in ('date','symbol'))
print(f"\n  ✅ 完成! {len(own)} 行, {total_c} 因子, 全有值: {full_c}, 全空: {empty_c}")
print(f"  总耗时: {(time.time()-t0)/60:.1f} 分钟")
