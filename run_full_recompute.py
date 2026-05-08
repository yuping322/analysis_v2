"""直接重算一天所有因子 - 跳过 format_raw_data"""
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
print(f"[{t0:.0f}] 重算: {date}")

from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.runner import get_commercial_symbols
from analysis_v2.core.cache import FactorStore
from analysis_v2.factor_compute.computer import FactorComputer
from analysis_v2.factor_compute.config import POSTPROCESS
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext

all_syms = get_commercial_symbols()
print(f"[{time.time()-t0:.0f}s] 股票: {len(all_syms)}")

# 获取所有因子（排除 AI/intraday/alpha 前缀）
all_factors = []
for f in FactorRegistry.list_factors():
    try:
        inst = FactorRegistry.get(f)
        if inst and inst.category != "intraday":
            all_factors.append(f)
    except:
        continue
all_factors = [f for f in all_factors]
print(f"[{time.time()-t0:.0f}s] 因子: {len(all_factors)}")

# 启动
base_ds = init_data_source("data_cache/market_data")
session = SessionDataSource(base_ds, all_syms, end_date=date)
DataSourceContext.set_data_source(session)
print(f"[{time.time()-t0:.0f}s] 数据源 ready")

# 计算
try:
    computer = FactorComputer(factor_names=all_factors, postprocess=POSTPROCESS)
    result = computer.compute(date, all_syms)
    df = result.df
finally:
    DataSourceContext.set_data_source(base_ds)

elapsed = time.time() - t0
print(f"[{elapsed:.0f}s] 结果: {len(df)} 行 x {len(df.columns)} 列, errors={len(result.errors)}")
if result.errors:
    for e in result.errors[:5]:
        print(f"  ERROR: {e}")

if df.empty:
    print("ABORT: no results")
    sys.exit(1)

# 写入 (force=True 完全覆盖，不 merge raw data — raw 值已在上次运行中写入)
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
half_c = sum((own[c].notna().sum() > len(own)*0.5) for c in own.columns if c not in ('date','symbol'))
empty_c = sum(own[c].notna().sum() == 0 for c in own.columns if c not in ('date','symbol'))

print(f"\n{'='*60}")
print(f"  完成! {len(own)} 行, {total_c} 因子")
print(f"  全非空: {full_c} | 过半有值: {half_c} | 全空: {empty_c}")
# Show previously empty factors now filled
key_empty = ['eps_ttm','roe_ttm','roa_ttm','roic_ttm','debt_to_equity_ratio',
             'current_ratio','quick_ratio','debt_to_asset_ratio','inventory_turnover_rate',
             'debt_to_tangible_equity_ratio','ebit','ebitda','net_debt','net_working_capital',
             'leverage','liquidity','current_asset_turnover_rate','total_asset_turnover_rate']
print(f"\n  之前全空的财务因子现在值:")
for col in key_empty:
    if col in own.columns:
        n = own[col].notna().sum()
        status = '✅' if n > len(own)*0.3 else ('⚠️' if n > 0 else '❌')
        print(f"    {status} {col:<30s}: {n}/{len(own)}")
print(f"\n  总耗时: {(time.time()-t0)/60:.1f} 分钟")
