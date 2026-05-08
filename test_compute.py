"""Minimal test - just compute size-derived factors directly"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

import pandas as pd
import numpy as np
import duckdb

t0 = time.time()

# Load valuation data directly
val = pd.read_parquet('data_cache/market_data/daily/stock_valuation/date=2026-04-29')
print(f"[{time.time()-t0:.1f}s] Valuation: {len(val)} rows")

# Get symbols
from analysis_v2.factor_compute.runner import get_commercial_symbols
syms = get_commercial_symbols()
print(f"[{time.time()-t0:.1f}s] Symbols: {len(syms)}")

# Compute size-derived directly
from analysis_v2.factor_compute.data import init_data_source
base_ds = init_data_source("data_cache/market_data")
print(f"[{time.time()-t0:.1f}s] Data source ready")

# Just compute cube_of_size directly from valuation data
mc = val['market_cap'].dropna()
mc = mc[mc > 0]
ln_mc = np.log(mc)
mu, sigma = ln_mc.mean(), ln_mc.std()
z = (ln_mc - mu) / sigma
z3 = z ** 3
X = np.column_stack([np.ones(len(z)), z.values])
coeff = np.linalg.lstsq(X, z3.values, rcond=None)[0]
resid = z3.values - X @ coeff
print(f"[{time.time()-t0:.1f}s] cube residual: μ={resid.mean():.4f}, σ={resid.std():.4f}")

# Build result
sym_list = val['symbol'].tolist()
date = '2026-04-29'
result = pd.DataFrame({'date': date, 'symbol': sym_list, 'cube_of_size': resid, 'non_linear_size': resid})
print(f"[{time.time()-t0:.1f}s] Result: {len(result)} rows")

# Load existing parquet and update
path = f'data_cache/factors/2026/{date}/factors.parquet'
existing = pd.read_parquet(path)
print(f"[{time.time()-t0:.1f}s] Existing: {len(existing)} rows x {len(existing.columns)} cols")

# Update only the size-derived columns
for col in ['cube_of_size', 'non_linear_size']:
    if col in existing.columns:
        existing = existing.drop(columns=[col])
existing = existing.merge(result, on=['date', 'symbol'], how='left')
print(f"[{time.time()-t0:.1f}s] After update: {len(existing.columns)} cols")

existing.to_parquet(path, index=False, compression='snappy')
print(f"[{time.time()-t0:.1f}s] Saved!")

own = pd.read_parquet(path)
print(f"\ncube_of_size: μ={own['cube_of_size'].dropna().mean():.4f}, σ={own['cube_of_size'].dropna().std():.4f}")
print(f"non_linear_size: n={own['non_linear_size'].dropna().count()}")
