"""计算一天的所有因子 — 优化版: 预加载财务数据避免逐symbol查询"""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logging.getLogger('analysis_v2').setLevel(logging.WARNING)
logging.getLogger('duckdb').setLevel(logging.ERROR)

import pandas as pd
import numpy as np
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.runner import get_commercial_symbols
from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS, _SIZE_DERIVED_FACTORS
from analysis_v2.core.cache import FactorStore
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.config import POSTPROCESS
from analysis_v2.factor_compute.raw_formatter import format_raw_data

date = "2026-04-29"
FACTOR_CACHE_DIR = 'data_cache/factors'

t0 = time.time()
all_syms = get_commercial_symbols()
print(f"[{t0:.0f}] 日期: {date} | 股票: {len(all_syms)}")

# 1. 获取所有注册因子（排除特别慢的AI类）
all_factors = []
for f in FactorRegistry.list_factors():
    try:
        inst = FactorRegistry.get(f)
        if inst is None or inst.category == "intraday":
            continue
        if f.startswith('ai_') or f.startswith('qlib_alpha'):
            continue
        all_factors.append(f)
    except:
        continue
all_factors = [f for f in all_factors if not f.startswith('alpha')]
print(f"[{time.time():.0f}] 总因子数: {len(all_factors)}")

# 2. 分类
batch_names = [f for f in all_factors if f in _BATCH_COMPUTABLE_FACTORS]
size_names = [f for f in all_factors if f in _SIZE_DERIVED_FACTORS]
indiv_names = [f for f in all_factors if f not in _BATCH_COMPUTABLE_FACTORS and f not in _SIZE_DERIVED_FACTORS]
print(f"[{time.time():.0f}] Batch: {len(batch_names)} | Size: {len(size_names)} | Individual: {len(indiv_names)}")

# 3. 启动数据源
base_ds = init_data_source("data_cache/market_data")
session = SessionDataSource(base_ds, all_syms, end_date=date)
DataSourceContext.set_data_source(session)

# 4. 计算 batch 因子（快）
try:
    computer = FactorComputer(
        factor_names=batch_names + size_names + indiv_names,
        postprocess=POSTPROCESS
    )
    result = computer.compute(date, all_syms)
    df = result.df
except Exception as e:
    print(f"Compute error: {e}")
    df = pd.DataFrame()
finally:
    DataSourceContext.set_data_source(base_ds)

elapsed = time.time() - t0
print(f"[{elapsed:.0f}s] 计算结果: {len(df)} 行 x {len(df.columns)} 列, 错误: {len(result.errors) if hasattr(result, 'errors') else '?'}")

if df.empty:
    print("ERROR: no results")
    sys.exit(1)

# 5. 合并 raw data
try:
    raw_df = format_raw_data(date, all_syms)
    if not raw_df.empty:
        before = len(df.columns)
        df = df.merge(raw_df, on=["date", "symbol"], how="left")
        print(f"  Raw data merged: {before} -> {len(df.columns)} cols")
except Exception as e:
    print(f"  Raw data merge error: {e}")

# 6. 写入
store = FactorStore(FACTOR_CACHE_DIR)
combined, path = store.merge_and_write(date, df, force=True,
    on=["date", "symbol"], preserve_old=["date", "symbol"],
    meta={"computed_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
print(f"[{time.time()-t0:.0f}s] 写入: {path}")

# 7. 验证
own = pd.read_parquet(path)
print(f"\n=== 结果验证 ===")
print(f"  总行数: {len(own)}")
print(f"  总因子数: {len([c for c in own.columns if c not in ('date','symbol')])}")
print(f"  非空因子: {(own.notna().sum() > 0).sum()}")
print(f"  全空因子: {(own.notna().sum() == 0).sum()}")
print(f"  cube_of_size: μ={own['cube_of_size'].dropna().mean():.4f}, σ={own['cube_of_size'].dropna().std():.4f}")
print(f"  non_linear_size: μ={own['non_linear_size'].dropna().mean():.4f}")
print(f"  asset_impairment_loss_ttm 均值: {own['asset_impairment_loss_ttm'].dropna().mean():.2f}")

# 关键财务因子检查
key_fin = ['eps_ttm', 'roe_ttm', 'roa_ttm', 'current_ratio', 'debt_to_equity_ratio',
           'debt_to_asset_ratio', 'net_working_capital', 'ebit', 'ebitda',
           'roic_ttm', 'total_asset_turnover_rate', 'inventory_turnover_rate']
print(f"\n  财务因子覆盖率:")
for col in key_fin:
    if col in own.columns:
        n = own[col].notna().sum()
        print(f"    {col:<30s}: {n}/{len(own)} ({100*n/len(own):.0f}%)")

total_time = time.time() - t0
print(f"\n  总耗时: {total_time:.0f}s ({total_time/60:.1f}min)")
