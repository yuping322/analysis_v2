#!/usr/bin/env python3
"""验证因子修复：重新计算修正后的因子与商业数据对比"""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from analysis_v2.factors import FactorRegistry
from analysis_v2.data.router import AutoDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext

# 初始化数据源
ds = AutoDataSource(cache_ttl=300)
DataSourceContext.set_data_source(ds)

# 加载商业CSV
comm = pd.read_csv('data_cache/ml_data/factors/2026/factors_20260429.csv')
comm['symbol'] = comm['instrument'].str.replace('.XSHE', '.SZ').str.replace('.XSHG', '.SH')

# 要验证的固定因子
TARGETS = {
    'cash_rate_of_sales': 'goods_service_cash_to_operating_revenue_ttm',
    'gross_profit_ttm': 'gross_profit_ttm',
    'net_profit_ttm': 'net_profit_ttm',
}

results = []
for target, factor_name in TARGETS.items():
    factor_cls = FactorRegistry.get(factor_name)
    if factor_cls is None:
        print(f"Factor {factor_name} not found")
        continue

    our_vals = {}
    symbols = comm['symbol'].unique()[:500]
    for i, sym in enumerate(symbols):
        try:
            series = factor_cls.compute(sym, end_date='2026-04-29', count=1)
            if series is not None and not series.empty:
                our_vals[sym] = series.iloc[-1]
        except Exception:
            pass
        if (i+1) % 100 == 0:
            print(f"  {factor_name}: {i+1}/{len(symbols)} processed")

    our = pd.Series(our_vals, name='our')
    their = comm.set_index('symbol')[target]

    common = our.index.intersection(their.index)
    o = our[common].astype(float)
    t = their[common].astype(float)
    mask = o.notna() & t.notna()
    n = mask.sum()
    if n >= 5:
        corr = o[mask].corr(t[mask])
        print(f"\n  {target}: n={n}, corr={corr:.4f}")
        results.append({'factor': target, 'n': n, 'corr': round(corr, 4)})
    else:
        print(f"\n  {target}: n={n}, too few samples")

print("\n" + "="*60)
print("Results:")
for r in results:
    print(f"  {r['factor']:30s} n={r['n']:>4d}  corr={r['corr']:.4f}")
