#!/usr/bin/env python3
"""Compute 10 factors for stock 002010.SZ on 2024-03-15"""
import sys
sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logging.getLogger("analysis_v2").setLevel(logging.WARNING)

import pandas as pd
import numpy as np

# Target
SYMBOL = "002010.SZ"
DATE = "2024-03-15"

# Factor names to compute
FACTORS = [
    "ma_5", "rsi_14", "macd_dif", "kdj_k", "boll_up",
    "atr_14", "roc_12", "volatility_20", "vol_5", "roe"
]

# Initialize data source
from analysis_v2.factor_compute.data import init_data_source
init_data_source("data_cache/market_data")

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS

# Check data availability first
ds = DataSourceContext.get_data_source()
print(f"Data source: {type(ds).__name__}")

# Check daily data
try:
    daily = ds.get_stock_daily(SYMBOL, end_date=DATE, count=100)
    print(f"Daily data type: {type(daily)}")
    if isinstance(daily, dict):
        for k, v in daily.items():
            print(f"  {k}: {len(v)} rows")
            print(f"  Columns: {v.columns.tolist()[:10]}")
    elif isinstance(daily, pd.DataFrame):
        print(f"  Rows: {len(daily)}")
        print(f"  Columns: {daily.columns.tolist()[:10]}")
except Exception as e:
    print(f"Error getting daily data: {e}")

# Check valuation data for roe
try:
    valuation = ds.get_valuation(SYMBOL, end_date=DATE)
    print(f"\nValuation data type: {type(valuation)}")
    if isinstance(valuation, dict):
        for k, v in valuation.items():
            print(f"  {k}: {len(v)} rows, cols: {v.columns.tolist()[:10]}")
    elif isinstance(valuation, pd.DataFrame):
        print(f"  Rows: {len(valuation)}")
        print(f"  Columns: {valuation.columns.tolist()[:10]}")
        if "roe" in valuation.columns:
            print(f"  ROE values: {valuation['roe'].dropna().head()}")
except Exception as e:
    print(f"Error getting valuation data: {e}")

# Compute batch factors
print("\n" + "="*60)
print(f"Computing batch factors for {SYMBOL} on {DATE}")
print("="*60)

computer = FactorComputer(factor_names=FACTORS, lookback_days=250)

# Override compute to only use batch factors
from analysis_v2.factor_compute.computer import FactorResult

original_compute = computer.compute

def batch_only_compute(self, date, symbols):
    batch_names = [n for n in self.factor_names if n in _BATCH_COMPUTABLE_FACTORS]
    print(f"Computing batch factors: {batch_names}")

    batch_result = self._compute_batch_factors(batch_names, symbols, date)

    if batch_result is not None and not batch_result.empty:
        return FactorResult(df=batch_result)
    return FactorResult(df=pd.DataFrame())

computer.compute = batch_only_compute.__get__(computer, type(computer))

result = computer.compute(DATE, [SYMBOL])

print(f"\nBatch result: {len(result.df)} rows, columns: {result.df.columns.tolist()}")

# Display batch results
if not result.df.empty:
    print("\n--- Batch Factors Results ---")
    for col in result.df.columns:
        if col not in ("date", "symbol"):
            val = result.df[col].iloc[0] if len(result.df) > 0 else np.nan
            print(f"  {col}: {val}")

# Now compute roe separately using FactorRegistry
print("\n--- Computing ROE via FactorRegistry ---")
from analysis_v2.factors.base import FactorRegistry

try:
    roe_factor = FactorRegistry.get("roe")
    if roe_factor is not None:
        print(f"Found roe factor: {type(roe_factor).__name__}")
        roe_result = roe_factor.compute(SYMBOL, end_date=DATE, count=10)
        print(f"ROE result: {roe_result}")
    else:
        print("ROE factor not found in registry")
except Exception as e:
    print(f"Error computing roe: {e}")
    import traceback
    traceback.print_exc()

# Try alternative: get roe from valuation data directly
print("\n--- Getting ROE from valuation directly ---")
try:
    val_data = ds.get_valuation(SYMBOL, end_date=DATE)
    if isinstance(val_data, dict):
        for sym, df in val_data.items():
            print(f"  {sym}: {df.shape}")
            if "roe" in df.columns:
                print(f"  ROE: {df['roe'].tail()}")
    elif isinstance(val_data, pd.DataFrame):
        if "roe" in val_data.columns:
            print(f"  ROE: {val_data['roe'].tail()}")
except Exception as e:
    print(f"Error: {e}")

# Summary
print("\n" + "="*60)
print("SUMMARY - 10 Factors for 002010.SZ on 2024-03-15")
print("="*60)

summary = {}
if not result.df.empty:
    for col in ["ma_5", "rsi_14", "macd_dif", "kdj_k", "boll_up", "atr_14", "roc_12", "volatility_20", "vol_5"]:
        if col in result.df.columns:
            summary[col] = result.df[col].iloc[0]

print("\nBatch-computable factors:")
for k, v in summary.items():
    print(f"  {k}: {v}")

print("\nroe: (need to check valuation data)")
# Try to get roe one more time
try:
    val = ds.get_valuation(SYMBOL, end_date=DATE)
    if isinstance(val, dict):
        for sym, df in val.items():
            if "roe" in df.columns:
                roe_val = df["roe"].iloc[-1] if len(df) > 0 else np.nan
                print(f"  roe: {roe_val}")
                summary["roe"] = roe_val
    elif isinstance(val, pd.DataFrame) and "roe" in val.columns:
        roe_val = val["roe"].iloc[-1]
        print(f"  roe: {roe_val}")
        summary["roe"] = roe_val
except Exception as e:
    print(f"  Could not get roe: {e}")

print("\n" + "="*60)
print("Final Results:")
print("="*60)
for k, v in summary.items():
    print(f"  {k}: {v}")