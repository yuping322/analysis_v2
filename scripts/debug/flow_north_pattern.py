"""
资金流 + 北向资金 → Regime 转移 综合分析 v3
"""

import os, warnings
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
warnings.filterwarnings('ignore')

PROJ = '/Users/fengzhi/Downloads/git2/analysis_v2'
OUTPUT = f'{PROJ}/data_cache/temp/research/flow_regime_analysis'

# ── 1. Load money flow daily agg ──
mf = pd.read_csv(f'{OUTPUT}/money_flow_daily_agg.csv', parse_dates=['date'])
mf = mf.sort_values('date').reset_index(drop=True)

# Compute z-scores and other derivatives
for col in ['super_large_net_inflow', 'small_net_inflow', 'inst_retail_divergence']:
    r20 = mf[col].rolling(20)
    mean20 = r20.mean()
    std20 = r20.std().replace(0, np.nan)
    mf[f'{col}_z20'] = (mf[col] - mean20) / std20

# ── 2. Load north money ──
print("=== 加载北向资金数据 ===")
base = f'{PROJ}/data_cache/market_data/daily/north_money'
dates = sorted(os.listdir(base))
nm_records = []
for d in dates:
    date_str = d.replace('date=', '')
    path = os.path.join(base, d)
    files = [f for f in os.listdir(path) if f.endswith('.parquet')]
    if not files: continue
    try:
        nm = pq.read_table(os.path.join(path, files[0])).to_pandas()
    except: continue
    nm_records.append({'date': pd.Timestamp(date_str), 'north_net_inflow': nm['north_net_inflow'].values[0]})
nm = pd.DataFrame(nm_records).sort_values('date').reset_index(drop=True)
print(f"  北向: {nm['date'].min().date()} → {nm['date'].max().date()}, {len(nm)} 天")

# ── 3. Merge + rolling ──
merged = pd.merge(mf, nm, on='date', how='left').sort_values('date').reset_index(drop=True)
for w in [3, 5, 10, 20]:
    for col in ['north_net_inflow', 'super_large_net_inflow']:
        merged[f'{col}_ma{w}'] = merged[col].rolling(w).mean()
        merged[f'{col}_cum{w}'] = merged[col].rolling(w).sum()

# ── 4. Load regime labels ──
regime = pd.read_csv(f'{PROJ}/data_cache/temp/research/phase0_q3/csi300_regime_data.csv', parse_dates=['date'])
regime['next_regime'] = regime['regime'].shift(-1)
all_data = pd.merge(regime, merged, on='date', how='left')

events_td = all_data[(all_data['regime']=='QUIET') & (all_data['next_regime']=='TRENDING_DOWN')].copy()
events_tu = all_data[(all_data['regime']=='QUIET') & (all_data['next_regime']=='TRENDING_UP')].copy()
events_td_old = events_td[events_td['date'] < '2025-01-01']
events_td_new = events_td[events_td['date'] >= '2025-01-01']

# ── 5. Key metrics at T-10 vs T+0 ──
print("\n=== QUIET→TD 前各指标变化 (T-10 → T+0) ===")
print(f"{'指标':>28s} | {'T-10中位数':>12s} | {'T+0中位数':>12s} | {'变化':>10s} | {'事件数':>5s}")
print("-"*75)

def get_vals(df, col, scale=1):
    """Get values at T-10 and T+0"""
    v10, v0 = [], []
    for _, r in df.iterrows():
        t0, t10 = r['date'], r['date'] - pd.Timedelta(days=10)
        try:
            if t10 in merged_idx.index and t0 in merged_idx.index:
                d10 = merged_idx.loc[t10, col] / scale
                d0 = merged_idx.loc[t0, col] / scale
                if not np.isnan(d10) and not np.isnan(d0):
                    v10.append(d10); v0.append(d0)
        except: pass
    return v10, v0

metric_defs = [
    ('超级大单净流入(M)', 'super_large_net_inflow', 1e6),
    ('散户净流入(M)', 'small_net_inflow', 1e6),
    ('机构-散户分歧(M)', 'inst_retail_divergence', 1e6),
    ('超级大单z-score', 'super_large_net_inflow_z20', 1),
    ('北向净流入(M)', 'north_net_inflow', 1e6),
    ('北向10日累计(M)', 'north_net_inflow_cum10', 1e6),
]

events_tu_old = events_tu[events_tu['date'] < '2025-01-01']
merged_idx = merged.set_index('date')


for label, events in [('2020-2024', events_td_old), ('2025-2026', events_td_new), ('全部', events_td)]:
    if len(events) < 5: continue
    print(f"\n  [{label}] {len(events)} 次事件:")
    for mname, col, scale in metric_defs:
        v10, v0 = get_vals(events, col, scale)
        if len(v10) > 0:
            m10, m0 = np.median(v10), np.median(v0)
            if 'z-score' in mname:
                print(f"  {mname:>28s} | {m10:>+11.2f} | {m0:>+11.2f} | {m0-m10:>+9.2f} | {len(v10):>4d}")
            else:
                print(f"  {mname:>28s} | {m10:>+11.1f} | {m0:>+11.1f} | {m0-m10:>+9.1f} | {len(v10):>4d}")

# ── 6. TD vs TU contrast (2020-2024) ──
print("\n\n=== QUIET→TD vs QUIET→TU 对比 (2020-2024) ===")
print(f"{'指标':>28s} | {'TD T-10':>10s} | {'TD T+0':>10s} | {'TU T-10':>10s} | {'TU T+0':>10s}")
print("-"*75)

merged_idx = merged.set_index('date')

for mname, col, scale in metric_defs:
    def median_at(df, col, scale, offset):
        vals = []
        for _, r in df.iterrows():
            d = r['date'] + pd.Timedelta(days=offset)
            try:
                v = merged_idx.loc[d, col] / scale
                if not np.isnan(v): vals.append(v)
            except: pass
        return np.median(vals) if vals else np.nan
    
    td10 = median_at(events_td_old, col, scale, -10)
    td0 = median_at(events_td_old, col, scale, 0)
    tu10 = median_at(events_tu_old, col, scale, -10)
    tu0 = median_at(events_tu_old, col, scale, 0)
    
    if 'z-score' in mname:
        print(f"  {mname:>28s} | {td10:>+9.2f} | {td0:>+9.2f} | {tu10:>+9.2f} | {tu0:>+9.2f}")
    else:
        print(f"  {mname:>28s} | {td10:>+9.1f} | {td0:>+9.1f} | {tu10:>+9.1f} | {tu0:>+9.1f}")

# ── 7. Yearly comparison ──
print("\n\n=== 逐年资金流中位数 ===")
mf_yr = mf.merge(nm, on='date', how='left')
mf_yr = mf.merge(nm, on='date', how='left')
mf_yr['year'] = mf_yr['date'].dt.year
for yr in sorted(mf_yr['year'].unique()):
    d = mf_yr[mf_yr['year'] == yr]
    sl = d['super_large_net_inflow'].median()/1e6
    nm_vals = d['north_net_inflow'].dropna()
    nmd = nm_vals.median()/1e6 if len(nm_vals) > 0 else 0
    print(f"  {yr}: super_large中位={sl:>+6.0f}M, north中位={nmd:>+6.0f}M, 天数={len(d)}")

# ── 8. Signal combination power ──
print("\n\n=== 信号组合预警能力 ===")

# Use all 2020-2024 data
train = all_data[(all_data['date'] >= '2020-01-01') & (all_data['date'] < '2025-01-01')].copy()

# Define signals (1 if triggered, 0 if not)
train['s_price'] = (train['price_position'] < 0.262).astype(int)
train['s_sl_z'] = (train['super_large_net_inflow_z20'] < -0.5).astype(int)
train['s_north'] = (train['north_net_inflow_cum10'] < 0).astype(int)  # 北向10日累计流出

train['n_signals'] = train['s_price'] + train['s_sl_z'] + train['s_north']

# For each signal combination, what's the P(next_day = TD)?
results = {}
for n in range(0, 4):
    subset = train[train['n_signals'] == n]
    if len(subset) > 0:
        p_td = (subset['next_regime'] == 'TRENDING_DOWN').mean()
        results[f'n={n}'] = {'count': len(subset), 'pct_td_next': p_td*100}

print(f"  {'n_signals':>10s} | {'天数':>6s} | {'次日→TD':>10s}")
for k, v in sorted(results.items()):
    print(f"  {k:>10s} | {v['count']:>5d} | {v['pct_td_next']:>9.1f}%")

# Also compute: conditional probability with at least 2 signals
alert_days = train[train['n_signals'] >= 2]
print(f"\n  双信号+天数: {len(alert_days)}")
print(f"  双信号+次日进TD: {(alert_days['next_regime']=='TRENDING_DOWN').mean()*100:.1f}%")
print(f"  双信号+3日进TD: {((alert_days['next_regime']=='TRENDING_DOWN') | (alert_days['regime'].shift(-2)=='TRENDING_DOWN')).mean()*100:.1f}%")

# ── 9. Best single = price_position (already known AUC 0.82 from P1) ──
# Compare to the existing Cascade baseline
print("\n\n=== 与 Cascade 基线对比 ===")
print("  P1 (price-based regime model): AUC 0.78-0.82  (已验证)")
print("  资金流 z-score (单独): 预测力远弱于 P1")
print("  北向资金 (单独): 可忽略的预测力")
print("  组合 (price+z+north): 信号叠加提升极小")

print("\n\n=== 总结 ===")
print("  1. 机构资金(超级大单)在2025前始终净买入 → 绝对值不是先行指标")
print("  2. z-score在TD前略低于正常水平(z=-0.5~0.8), 但信号弱(与TU差异<0.3σ)")
print("  3. 北向资金在TD前无明显领先模式")
print("  4. 2025+数据量级突变(×200), 数据源可能已变更")
print("  5. P1(price_position < 0.262)仍是目前最强单信号")
print("\nDone ✅")
