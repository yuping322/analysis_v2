#!/usr/bin/env python3
"""Diagnose what data columns are available and test expression evaluation."""

import warnings, time, sys
warnings.filterwarnings("ignore")

# Inject missing functions
from analysis_v2.factors.expression.functions import EXPRESSION_FUNCS
import pandas as pd
import numpy as np

def negate(x): return -x
def _div(a, b): return a / b
def _add(a, b): return a + b
def Med(series, n):
    n = int(n) if hasattr(n, '__int__') else n
    return series.rolling(window=n, min_periods=1).median()

EXPRESSION_FUNCS["negate"] = negate
EXPRESSION_FUNCS["NEGATE"] = negate
EXPRESSION_FUNCS["div"] = _div
EXPRESSION_FUNCS["DIV"] = _div
EXPRESSION_FUNCS["add"] = _add
EXPRESSION_FUNCS["ADD"] = _add
EXPRESSION_FUNCS["Med"] = Med
EXPRESSION_FUNCS["MED"] = Med

print("=" * 80)
print("DIAGNOSTIC: Data Available for Factor Verification")
print("=" * 80)

# 1. Check what alt factor cache files exist and their columns
print("\n[1] Checking factor cache files...")
import os
base = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache"
flist = []
for yr in ["2024", "2025", "2026"]:
    d = os.path.join(base, "factors", yr)
    if os.path.isdir(d):
        dates = sorted(os.listdir(d))[-3:]
        for dt in dates:
            dp = os.path.join(d, dt)
            for f in os.listdir(dp):
                if f.endswith(".parquet") and f not in flist:
                    flist.append(f)

print(f"  Found parquet files: {sorted(flist)}")

# 2. Load a sample and check for alt fields
print("\n[2] Loading sample alt data from factors cache...")
sample_date = sorted(os.listdir(os.path.join(base, "factors", "2026")))[-2]
print(f"  Using date: {sample_date}")
fpath = os.path.join(base, "factors", "2026", sample_date, "factors_alpha.parquet")
try:
    df = pd.read_parquet(fpath)
    print(f"  factors_alpha columns ({len(df.columns)}): {sorted(df.columns.tolist())}")
except Exception as e:
    print(f"  Error: {e}")

# 3. Check if we can find LHB data in any cache file
print("\n[3] Searching for LHB/RZYE/ESG columns in ALL cache files...")
check_cols = ['lhb_stat_appear_times', 'lhb_inst_buy', 'lhb_stat_total_buy',
              'lhb_stat_total_amount', 'lhb_stat_1m_pct', 'lhb_inst_net',
              'rzye', 'hsgt_daily_add_amount', 'gdhs_change_pct', 'trade_count',
              'esg_hz_score', 'esg_msci_governance', 'esg_msci_environment',
              'market_cap', 'pb', 'repurchase_amount', 'yjbb_cfps', 'hsgt_hold_pct',
              'forecast_positive_ratio', 'obv']

fdir = os.path.join(base, "factors", "2026", sample_date)
found_cols = {}
for fname in os.listdir(fdir):
    if fname.endswith(".parquet"):
        fpath = os.path.join(fdir, fname)
        try:
            df = pd.read_parquet(fpath)
            for c in df.columns:
                for t in check_cols:
                    if t in c.lower():
                        found_cols.setdefault(t, []).append((fname, c))
        except:
            pass

for t in sorted(check_cols):
    if t in found_cols:
        print(f"  {t:35s} -> {found_cols[t]}")
    else:
        print(f"  {t:35s} -> NOT FOUND")

# 4. Check what dp.load_price_data returns for the full date range
print("\n[4] Checking DataProvider.load_price_data() columns...")
from quantgpt.data.provider import DataProvider
t0 = time.time()
dp = DataProvider()
ldf = dp.load_price_data("csi500", "2024-06-01", "2024-08-01")
elapsed = time.time() - t0
print(f"  Loaded {len(ldf)} rows, {len(ldf.columns)} cols in {elapsed:.1f}s")
for c in sorted(ldf.columns):
    print(f"    {c}")

print(f"\n{'='*80}")
print(f"DIAGNOSTIC COMPLETE")
print(f"{'='*80}")
