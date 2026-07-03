"""
溢价率 × 资金流交叉分析：价格-资金流背离是否能领先 Regime 转移

Hypothesis:
  premium_high_flow_low  → price optimism + institutional selling → TD ahead
  premium_low_flow_high  → price pessimism + institutional buying → TU ahead
"""

import os, warnings
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
warnings.filterwarnings('ignore')

PROJ = '/Users/fengzhi/Downloads/git2/analysis_v2'
CACHE = f'{PROJ}/data_cache'
OUTPUT = f'{CACHE}/temp/research/flow_regime_analysis'

# ── 1. Load data ──
print("="*60)
print("溢价率 × 资金流交叉分析")
print("="*60)

# Regime labels
reg = pd.read_csv(f'{CACHE}/temp/research/phase0_q3/csi300_regime_data.csv', parse_dates=['date'])
reg['next_regime'] = reg['regime'].shift(-1)

# Money flow daily agg
mf = pd.read_csv(f'{OUTPUT}/money_flow_daily_agg.csv', parse_dates=['date'])

# Premium
pm = pq.read_table(f'{PROJ}/data_cache/market_data/daily/premium/premium_regime.parquet').to_pandas()
pm['date'] = pd.to_datetime(pm['date'])

# ── 2. Merge ──
merged = reg.merge(mf, on='date', how='left').merge(pm, on='date', how='left', suffixes=('', '_prem'))
print(f"合并数据: {len(merged)} 天, {merged['date'].min().date()} → {merged['date'].max().date()}")

# ── 3. Compute derived signals ──

# Premium acceleration (5-day change)
merged['prem_accel_5'] = merged['premium'].diff(5)
merged['prem_accel_3'] = merged['premium'].diff(3)

# z-scores for money flow (overlapping window)
for col in ['super_large_net_inflow', 'small_net_inflow', 'inst_retail_divergence']:
    r40 = merged[col].rolling(40, min_periods=20)
    merged[f'{col}_z40'] = (merged[col] - r40.mean()) / r40.std().replace(0, np.nan)

# Premium percentiles (rolling 40d to avoid lookahead)
merged['prem_pct40'] = merged['premium'].rolling(40, min_periods=20).rank(pct=True)

# ── 4. Divergence signals ──
# premium_high_flow_low: premium in top 30%, super_large z in bottom 30%
merged['d_prem_high_flow_low'] = (
    (merged['prem_pct40'] > 0.7) & 
    (merged["super_large_net_inflow_z40"] < -0.5)
).astype(int)

# premium_low_flow_high: premium in bottom 30%, super_large z in top 30%
merged['d_prem_low_flow_high'] = (
    (merged['prem_pct40'] < 0.3) & 
    (merged["super_large_net_inflow_z40"] > 0.5)
).astype(int)

# Pre-existing signal: price_position threshold
merged['d_price_pos'] = (merged['price_position'] < 0.262).astype(int)

print("\n" + "="*60)
print("信号概览")
print("="*60)
print(f"  premium_high_flow_low (背离看空): {merged['d_prem_high_flow_low'].sum()} 天")
print(f"  premium_low_flow_high (背离看多): {merged['d_prem_low_flow_high'].sum()} 天")
print(f"  price_pos < 0.262 (已有P1阈值): {merged['d_price_pos'].sum()} 天")

# ── 5. Event study: regime transitions → what happens at T=0 ──
print("\n" + "="*60)
print("事件分析: QUIET→TD 前 divergence信号分布")
print("="*60)

for label, events in [('2020-2024', merged[(merged['date'] >= '2020-01-01') & (merged['date'] < '2025-01-01')])]:
    td_mask = (events['regime'] == 'QUIET') & (events['next_regime'] == 'TRENDING_DOWN')
    td_events = events[td_mask]
    
    print(f"\n  [{label}] QUIET→TD 事件: {len(td_events)}")
    if len(td_events) < 5:
        continue
    
    # Look at signals in T-5 to T-1 window before each TD
    signals_before = {'d_prem_high_flow_low': [], 'd_prem_low_flow_high': [], 'd_price_pos': []}
    for _, r in td_events.iterrows():
        t0 = r['date']
        window = events[(events['date'] >= t0 - pd.Timedelta(days=10)) & (events['date'] < t0)]
        for sig in signals_before:
            signals_before[sig].append(window[sig].max())
    
    print(f"  T-10到T-1窗口内信号触发率:")
    for sig, vals in signals_before.items():
        trigger_rate = np.mean(vals) * 100
        print(f"    {sig:>30s}: {trigger_rate:>5.1f}%")

# ── 6. Signal combination: divergence + price_position ──
print("\n" + "="*60)
print("信号组合预警能力 (2020-2024)")
print("="*60)

train = merged[(merged['date'] >= '2020-01-01') & (merged['date'] < '2025-01-01')].copy()
train['n_signals'] = train['d_price_pos'] + train['d_prem_high_flow_low'] + train['d_prem_low_flow_high']

print(f"\n  {'n_signals':>10s} | {'天数':>6s} | {'次日→TD':>10s} | {'3日内→TD':>10s} | {'次日→TU':>10s}")
print("-"*60)
for n in range(0, 4):
    subset = train[train['n_signals'] == n]
    if len(subset) == 0:
        continue
    p_td = (subset['next_regime'] == 'TRENDING_DOWN').mean() * 100
    p_td3 = ((subset['next_regime'] == 'TRENDING_DOWN') | 
             (subset['regime'].shift(-1) == 'TRENDING_DOWN') | 
             (subset['regime'].shift(-2) == 'TRENDING_DOWN')).loc[subset.index].mean() * 100
    p_tu = (subset['next_regime'] == 'TRENDING_UP').mean() * 100
    print(f"  n={n:>4d}       | {len(subset):>5d} | {p_td:>9.1f}% | {p_td3:>9.1f}% | {p_tu:>9.1f}%")

# ── 7. Divergence-specific: premium_high_flow_low → TD probability ──
print("\n" + "="*60)
print("背离信号详解")
print("="*60)

for sig_name, sig_col in [('premium_high_flow_low (看空背离)', 'd_prem_high_flow_low'),
                          ('premium_low_flow_high (看多背离)', 'd_prem_low_flow_high'),
                          ('price_pos < 0.262', 'd_price_pos')]:
    
    triggered = train[train[sig_col] == 1]
    not_trig = train[train[sig_col] == 0]
    
    p_td_trig = (triggered['next_regime'] == 'TRENDING_DOWN').mean() * 100 if len(triggered) > 0 else 0
    p_td_not = (not_trig['next_regime'] == 'TRENDING_DOWN').mean() * 100 if len(not_trig) > 0 else 0
    p_tu_trig = (triggered['next_regime'] == 'TRENDING_UP').mean() * 100 if len(triggered) > 0 else 0
    p_tu_not = (not_trig['next_regime'] == 'TRENDING_UP').mean() * 100 if len(not_trig) > 0 else 0
    
    print(f"\n  {sig_name}")
    print(f"    触发天数: {len(triggered)} / {len(train)} ({len(triggered)/len(train)*100:.1f}%)")
    print(f"    触发→次日TD: {p_td_trig:.1f}% (vs 未触发→TD: {p_td_not:.1f}%)")
    print(f"    触发→次日TU: {p_tu_trig:.1f}% (vs 未触发→TU: {p_tu_not:.1f}%)")

# ── 8. 3-day divergence persistence ──
print("\n" + "="*60)
print("持续性分析: 背离信号连续触发")
print("="*60)

train['prem_high_flow_low_3d'] = train['d_prem_high_flow_low'].rolling(3).min()
n_persistent = train['prem_high_flow_low_3d'].sum()
persistent = train[train['prem_high_flow_low_3d'] == 1]
p_td_persist = (persistent['next_regime'] == 'TRENDING_DOWN').mean() * 100 if len(persistent) > 0 else 0
print(f"  连续3天背离看空触发: {n_persistent} 天")
print(f"  连续3天背离→次日TD: {p_td_persist:.1f}%")

train['prem_low_flow_high_3d'] = train['d_prem_low_flow_high'].rolling(3).min()
n_persistent_tu = train['prem_low_flow_high_3d'].sum()
persistent_tu = train[train['prem_low_flow_high_3d'] == 1]
p_tu_persist = (persistent_tu['next_regime'] == 'TRENDING_UP').mean() * 100 if len(persistent_tu) > 0 else 0
print(f"  连续3天背离看多触发: {n_persistent_tu} 天")
print(f"  连续3天背离→次日TU: {p_tu_persist:.1f}%")

# ── 9. Comparison with Cascade baseline ──
print("\n" + "="*60)
print("与 Cascade 基线对比")
print("="*60)
print("""
信号                | AUC/精度               | 触发率     | 实用性
P1 (price_pos)      | AUC 0.78-0.82          | ~2-3次/年  | ⭐ 主干信号
premium_high_flow   | 本次分析结果             | 待定       | ???
premium_low_flow    | 本次分析结果             | 待定       | ???
组合 (全部3信号)     | 待定                    | 待定       | ???
""")
print("\nDone ✅")
