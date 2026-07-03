"""
资金流分歧事件分析 v2:
- 用中位数替代均值 (抗极值)
- 看变化率 (z-score vs 20天滚动) 替代绝对值
- 看分歧度 (inst - retail) 的趋势变化
- 单独标注 2025 后的异常事件
"""

import os, json, warnings
import pandas as pd
import numpy as np
warnings.filterwarnings('ignore')

PROJ = '/Users/fengzhi/Downloads/git2/analysis_v2'
OUTPUT = f'{PROJ}/data_cache/temp/research/flow_regime_analysis'

# ── 1. Load data ──
mf = pd.read_csv(f'{OUTPUT}/money_flow_daily_agg.csv', parse_dates=['date'])
regime = pd.read_csv(f'{PROJ}/data_cache/temp/research/phase0_q3/csi300_regime_data.csv', 
                     parse_dates=['date'])

# ── 2. Add rolling z-scores ──
mf = mf.sort_values('date').reset_index(drop=True)
for col in ['super_large_net_inflow', 'small_net_inflow', 'inst_retail_divergence']:
    roll_mean = mf[col].rolling(20).mean()
    roll_std = mf[col].rolling(20).std()
    mf[f'{col}_z20'] = (mf[col] - roll_mean) / roll_std.replace(0, np.nan)

# Also compute change from N days ago
for col in ['super_large_net_inflow', 'small_net_inflow']:
    mf[f'{col}_d5'] = mf[col] - mf[col].shift(5)
    mf[f'{col}_d10'] = mf[col] - mf[col].shift(10)

# ── 3. Find QUIET→TD and QUIET→TU events ──
regime['next_regime'] = regime['regime'].shift(-1)
merged = pd.merge(regime, mf, on='date', how='left')

events_td = merged[(merged['regime']=='QUIET') & (merged['next_regime']=='TRENDING_DOWN')].copy()
events_tu = merged[(merged['regime']=='QUIET') & (merged['next_regime']=='TRENDING_UP')].copy()

# Separate recent (2025+) and older events
events_td_old = events_td[events_td['date'] < '2025-01-01']
events_td_new = events_td[events_td['date'] >= '2025-01-01']
events_tu_old = events_tu[events_tu['date'] < '2025-01-01']
events_tu_new = events_tu[events_tu['date'] >= '2025-01-01']

# ── 4. Event study with median ──
def event_study_robust(events, mf_agg, label):
    """用中位数 + 分位数做事件分析"""
    mf_idx = mf_agg.set_index('date')
    cols = ['super_large_net_inflow', 'small_net_inflow', 'inst_retail_divergence',
            'super_large_net_inflow_z20']
    
    offsets = list(range(-10, 6))  # T-10 to T+5
    results = {}
    
    for col in cols:
        vals = {}
        for off in offsets:
            day_vals = []
            for _, evt in events.iterrows():
                d = evt['date'] + pd.Timedelta(days=off)
                if d in mf_idx.index:
                    day_vals.append(mf_idx.loc[d, col])
            vals[off] = np.array(day_vals)
        
        medians = [np.median(vals[o]) for o in offsets]
        q25 = [np.percentile(vals[o], 25) for o in offsets]
        q75 = [np.percentile(vals[o], 75) for o in offsets]
        pct_pos = [(vals[o] > 0).mean() for o in offsets]
        
        results[col] = {
            'offsets': offsets,
            'median': medians,
            'q25': q25,
            'q75': q75,
            'pct_pos': pct_pos,
        }
    
    return results

def print_robust_results(results, label):
    print(f"\n{'='*70}")
    print(f"【{label}】")
    print(f"{'='*70}")
    
    for col in ['super_large_net_inflow', 'small_net_inflow', 'inst_retail_divergence', 'super_large_net_inflow_z20']:
        r = results[col]
        print(f"\n  {col}:")
        header = f"    {'offset':>6s} | {'median':>12s} | {'Q25':>12s} | {'Q75':>12s} | {'%pos':>6s}"
        if col == 'super_large_net_inflow_z20':
            header = f"    {'offset':>6s} | {'median':>12s} | {'Q25':>12s} | {'Q75':>12s}"
        print(header)
        print(f"    {'-'*54}")
        for i, off in enumerate(r['offsets']):
            if off in [-10, -7, -5, -3, -1, 0, 1, 3, 5]:
                if col == 'super_large_net_inflow_z20':
                    print(f"    T{off:+4d} | {r['median'][i]:>+12.2f} | {r['q25'][i]:>+12.2f} | {r['q75'][i]:>+12.2f}")
                else:
                    print(f"    T{off:+4d} | {r['median'][i]/1e6:>+12.1f}M | {r['q25'][i]/1e6:>+12.1f}M | {r['q75'][i]/1e6:>+12.1f}M | {r['pct_pos'][i]:>6.1%}")

# ── 5. Pre/Post 2025 comparison ──
for label, ev_old, ev_new in [
    ('QUIET→TD (全)', events_td, None),
    ('QUIET→TU (全)', events_tu, None),
]:
    r = event_study_robust(ev_old, mf, label)
    print_robust_results(r, label)

for label, ev_old, ev_new in [
    ('QUIET→TD (2020-2024)', events_td_old, events_td_new),
    ('QUIET→TU (2020-2024)', events_tu_old, events_tu_new),
]:
    if len(ev_old) > 5:
        r = event_study_robust(ev_old, mf, label)
        print_robust_results(r, label)
    if ev_new is not None and len(ev_new) > 3:
        r = event_study_robust(ev_new, mf, f'{label.replace("2020-2024","2025-2026")}')
        print_robust_results(r, f'  (续: {label.replace("2020-2024","2025-2026")})')

# ── 6. Key metric: divergence trend ──
print("\n" + "="*70)
print("关键发现: inst_retail_divergence 在 TD前的趋势")
print("="*70)

for label, ev in [('QUIET→TD', events_td), ('QUIET→TU', events_tu)]:
    print(f"\n  【{label}】")
    mf_idx = mf.set_index('date')
    
    changes = []
    for _, evt in ev.iterrows():
        t0 = evt['date']
        # divergence at T-10 vs T-0
        d_10 = mf_idx.loc[t0 - pd.Timedelta(days=10), 'inst_retail_divergence'] if (t0 - pd.Timedelta(days=10)) in mf_idx.index else np.nan
        d_0 = mf_idx.loc[t0, 'inst_retail_divergence'] if t0 in mf_idx.index else np.nan
        if not np.isnan(d_10) and not np.isnan(d_0):
            changes.append({
                'date': t0,
                'div_T10': d_10,
                'div_T0': d_0,
                'change': d_0 - d_10,
                'worsening': d_0 < d_10,  # divergence increasing (more negative)
            })
    
    chg = pd.DataFrame(changes)
    print(f"    事件数: {len(chg)}")
    print(f"    分歧加剧(T0 < T-10): {chg['worsening'].sum()}/{len(chg)} = {chg['worsening'].mean()*100:.0f}%")
    print(f"    分歧变化中位数: {chg['change'].median()/1e6:.1f}M")
    print(f"    T-10分歧中位数: {chg['div_T10'].median()/1e6:.1f}M")
    print(f"    T+0 分歧中位数: {chg['div_T0'].median()/1e6:.1f}M")

print("\n" + "="*70)
print("Done ✅")
