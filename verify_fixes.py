"""快速验证修复效果 - 仅重算受影响的因子"""
import sys, time
sys.path.insert(0, '.')
import warnings; warnings.filterwarnings("ignore")
import logging
logging.basicConfig(level=logging.WARNING)
logging.getLogger('analysis_v2').setLevel(logging.WARNING)
logging.getLogger('duckdb').setLevel(logging.ERROR)

import pandas as pd
import numpy as np
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.runner import get_commercial_symbols
from analysis_v2.factor_compute.computer import FactorComputer
from analysis_v2.core.cache import FactorStore
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext

t0 = time.time()
date = "2026-04-29"
FACTOR_CACHE_DIR = 'data_cache/factors'

# Limit symbols for speed
all_syms = get_commercial_symbols()[:500]  # enough for cross-sectional
print(f"日期: {date}, 股票: {len(all_syms)}")

base_ds = init_data_source("data_cache/market_data")
session = SessionDataSource(base_ds, all_syms, end_date=date)
DataSourceContext.set_data_source(session)

# Only compute the FIXED factors
fix_factors = [
    'asset_impairment_loss_ttm',
    'cube_of_size', 'non_linear_size',
    'size', 'natural_log_of_market_cap',
    # H/I financial factors
    'eps_ttm', 'roe_ttm', 'roa_ttm', 'debt_to_equity_ratio',
    'debt_to_tangible_equity_ratio', 'current_ratio', 'quick_ratio',
    'debt_to_asset_ratio', 'net_working_capital',
    'ebit', 'ebitda', 'roic_ttm', 'rnoa_ttm',
    'cash_and_equivalents_per_share', 'total_asset_growth_rate',
    'inventory_turnover_rate', 'net_asset_growth_rate',
    'operating_profit_per_share', 'operating_revenue_per_share',
    'fixed_asset_ratio', 'fixed_assets_turnover_rate',
    'current_asset_turnover_rate', 'total_asset_turnover_rate',
    'equity_turnover_rate', 'intangible_asset_ratio',
    'net_debt', 'leverage', 'liquidity', 'operating_assets',
    'financial_liability', 'financial_assets',
    'capital_reserve_fund_per_share', 'retained_earnings',
    'retained_earnings_per_share',
    'long_debt_to_asset_ratio', 'long_term_debt_to_asset_ratio',
    'long_debt_to_working_capital_ratio',
]
# Filter to only registered factors
all_registered = [f for f in FactorRegistry.list_factors() if FactorRegistry.get(f) is not None]
fix_factors = [f for f in fix_factors if f in all_registered]
print(f"重算因子: {len(fix_factors)}")

try:
    computer = FactorComputer(factor_names=fix_factors, postprocess={})
    result = computer.compute(date, all_syms)
    df = result.df
finally:
    DataSourceContext.set_data_source(base_ds)

print(f"结果: {len(df)} 行 x {len(df.columns)} 列")

# Read existing, merge with new, write
store = FactorStore(FACTOR_CACHE_DIR)
existing_path = f'{FACTOR_CACHE_DIR}/2026/{date}/factors.parquet'
old = pd.read_parquet(existing_path) if __import__('os').path.exists(existing_path) else pd.DataFrame()

if not old.empty:
    # Update fixed columns in existing data
    for col in df.columns:
        if col not in ('date', 'symbol'):
            old_cols = [c for c in old.columns if c not in ('date', 'symbol')]
            # Drop old columns then merge
    combined = old.drop(columns=[c for c in df.columns if c not in ('date', 'symbol') and c in old.columns])
    combined = combined.merge(df, on=['date', 'symbol'], how='outer')
else:
    combined = df

combined.to_parquet(existing_path, index=False, compression='snappy')
print(f"已写入: {existing_path}")

# === VERIFY ===
own = pd.read_parquet(existing_path)

print("\n=== 修复1: cube_of_size / non_linear_size ===")
for col in ['cube_of_size', 'non_linear_size']:
    s = own[col].dropna()
    print(f"  {col:<25s}: n={len(s):>4}, μ={s.mean():>8.4f}, σ={s.std():>8.4f}, range=[{s.min():>8.4f},{s.max():>8.4f}]")
    verdict = '✅ 截面正交化成功!' if abs(s.mean()) < 1 else ('❌ 正交化未生效' if s.std() > 100 else '⚠️')
    print(f"  → {verdict}")

print("\n=== 修复2: asset_impairment_loss_ttm 符号 ===")
col = 'asset_impairment_loss_ttm'
if col in own.columns:
    s = own[col].dropna()
    print(f"  {col}: n={len(s)}, μ={s.mean():.2f}, range=[{s.min():.2f},{s.max():.2f}]")
    print(f"  → {'✅ 正值, 符号修复!' if s.mean() > 0 else '❌ 仍为负'}")

print("\n=== 修复3: 财务因子覆盖率 ===")
total = len(own)
for col in fix_factors:
    if col in ('cube_of_size', 'non_linear_size', 'asset_impairment_loss_ttm', 'size', 'natural_log_of_market_cap'):
        continue
    if col in own.columns:
        n = own[col].notna().sum()
        pct = n / total * 100
        status = '✅' if n > total * 0.3 else ('⚠️' if n > total * 0.05 else '❌')
        print(f"  {status} {col:<35s}: {n:>4}/{total} ({pct:>5.1f}%)")

# === Compare with commercial ===
print("\n=== 与商业源对比验证 ===")
comm = pd.read_csv('data_cache/ml_data/factors/2026/factors_20260429.csv')
comm['symbol'] = comm['instrument'].str.replace('.XSHE', '.SZ').str.replace('.XSHG', '.SH')
common = list(set(own['symbol']) & set(comm['symbol']))
c_idx = comm.set_index('symbol').loc[common]
o_idx = own.set_index('symbol').loc[common]

compare_cols = ['asset_impairment_loss_ttm', 'cube_of_size', 'non_linear_size',
                'size', 'natural_log_of_market_cap', 'eps_ttm']
for col in compare_cols:
    if col not in own.columns or col not in comm.columns:
        continue
    cv = c_idx[col].astype(float)
    ov = o_idx[col].astype(float)
    mask = cv.notna() & ov.notna()
    if mask.sum() < 3:
        print(f"  {col:<30s}: 配对太少 ({mask.sum()})")
        continue
    r = cv[mask].corr(ov[mask])
    d = (cv[mask] - ov[mask]).abs().mean()
    print(f"  {col:<30s}: ρ={r:.4f}, mean|Δ|={d:.4f}, pairs={mask.sum()}")
    if abs(r) > 0.99:
        print(f"  {'→ ✅ 匹配!' if r > 0.99 else '→ ⚠️ 部分匹配'}")

print(f"\n总耗时: {time.time()-t0:.1f}s")
