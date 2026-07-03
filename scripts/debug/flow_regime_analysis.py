"""
资金流分歧 → Regime 转移 事件分析
观察 A: 机构的 super_large 资金流是否领先 QUIET→TD/QUIET→TU 转移

输出: data_cache/temp/research/flow_regime_analysis/
"""

import os, sys, json
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

PROJ = '/Users/fengzhi/Downloads/git2/analysis_v2'
MONEY_FLOW_DIR = f'{PROJ}/data_cache/market_data/daily/money_flow'
REGIME_CSV = f'{PROJ}/data_cache/temp/research/phase0_q3/csi300_regime_data.csv'
OUTPUT_DIR = f'{PROJ}/data_cache/temp/research/flow_regime_analysis'

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 1. Build daily market-level money flow time series ──
print("=" * 60)
print("步骤 1/3: 构建市场级资金流日度序列")
print("=" * 60)

CACHE_CSV = f'{OUTPUT_DIR}/money_flow_daily_agg.csv'
if os.path.exists(CACHE_CSV):
    print(f" 发现缓存 -> {CACHE_CSV}")
    mf_agg = pd.read_csv(CACHE_CSV, parse_dates=['date'])
else:
    dates = sorted(os.listdir(MONEY_FLOW_DIR))
    records = []
    for i, d in enumerate(dates):
        if i % 200 == 0:
            print(f"  进度: {i}/{len(dates)} ({i/len(dates)*100:.0f}%)")
        date_str = d.replace('date=', '')
        path = os.path.join(MONEY_FLOW_DIR, d)
        files = [f for f in os.listdir(path) if f.endswith('.parquet')]
        if not files:
            continue
        try:
            df = pq.read_table(os.path.join(path, files[0])).to_pandas()
        except Exception as e:
            print(f"  读取失败 {d}: {e}")
            continue
        
        rec = {'date': pd.Timestamp(date_str), 'n_stocks': len(df)}
        for col in ['super_large_net_inflow', 'large_net_inflow', 
                     'medium_net_inflow', 'small_net_inflow', 'net_inflow']:
            rec[col] = df[col].sum()
        # 分歧指标: 机构净买入 vs 散户净买入
        rec['inst_retail_divergence'] = rec['super_large_net_inflow'] - rec['small_net_inflow']
        rec['inst_share'] = rec['super_large_net_inflow'] / max(abs(rec['net_inflow']), 1)
        records.append(rec)
    
    mf_agg = pd.DataFrame(records)
    # 加滚动指标
    mf_agg = mf_agg.sort_values('date').reset_index(drop=True)
    for window in [3, 5, 10]:
        for col in ['super_large_net_inflow', 'small_net_inflow', 'net_inflow', 'inst_retail_divergence']:
            mf_agg[f'{col}_ma{window}'] = mf_agg[col].rolling(window).mean()
        # 累计净流入
        mf_agg[f'super_large_cum{window}'] = mf_agg['super_large_net_inflow'].rolling(window).sum()
        mf_agg[f'small_cum{window}'] = mf_agg['small_net_inflow'].rolling(window).sum()
    
    mf_agg.to_csv(CACHE_CSV, index=False)
    print(f"  已缓存 {len(mf_agg)} 天 → {CACHE_CSV}")

print(f"  资金流序列: {mf_agg['date'].min().date()} → {mf_agg['date'].max().date()}, {len(mf_agg)} 天")
print()

# ── 2. Load regime labels and identify events ──
print("=" * 60)
print("步骤 2/3: 识别 Regime 转移事件")
print("=" * 60)

regime = pd.read_csv(REGIME_CSV, parse_dates=['date'])
regime['next_regime'] = regime['regime'].shift(-1)

# Merge money flow data
merged = pd.merge(regime, mf_agg, on='date', how='left')

# Event study: find QUIET→TD and QUIET→TU events within money_flow date range
mf_start = mf_agg['date'].min()
mf_end = mf_agg['date'].max()

events_td = merged[(merged['regime']=='QUIET') & 
                   (merged['next_regime']=='TRENDING_DOWN') &
                   (merged['date'] >= mf_start) &
                   (merged['date'] <= mf_end)].copy()

events_tu = merged[(merged['regime']=='QUIET') & 
                   (merged['next_regime']=='TRENDING_UP') &
                   (merged['date'] >= mf_start) &
                   (merged['date'] <= mf_end)].copy()

print(f"  QUIET→TD (在资金流覆盖范围内): {len(events_td)} 次")
print(f"  QUIET→TU (在资金流覆盖范围内): {len(events_tu)} 次")

# Show first/last few events
for label, ev in [('TD', events_td), ('TU', events_tu)]:
    print(f"\n  {label} 事件:")
    for _, r in ev.iterrows():
        print(f"    {r['date'].date()} | ret_20d={r['ret_20d']:.4f} | price_pos={r['price_position']:.3f} | "
              f"super_large={r['super_large_net_inflow']/1e6:.0f}M | inst_div={r['inst_retail_divergence']/1e6:.0f}M")

print()

# ── 3. Event Study: align to T=0 ──
print("=" * 60)
print("步骤 3/3: Event Study — T-10 到 T+5 窗口")
print("=" * 60)

def event_study(events, mf_agg, window=(-10, 5)):
    """对齐到事件日 T=0, 取 window 窗口的平均值"""
    mf_agg_idx = mf_agg.set_index('date')
    cols_interest = ['super_large_net_inflow', 'small_net_inflow', 'net_inflow',
                     'inst_retail_divergence', 'inst_share', 'n_stocks']
    
    results = []
    for _, evt in events.iterrows():
        t0 = evt['date']
        aligned = {}
        for offset in range(window[0], window[1]+1):
            d = t0 + timedelta(days=offset)
            if d in mf_agg_idx.index:
                row = mf_agg_idx.loc[d]
                for col in cols_interest:
                    aligned[f'{col}_T{offset:+d}'] = row[col]
        aligned['event_date'] = t0
        aligned['ret_20d'] = evt['ret_20d']
        aligned['price_position'] = evt['price_position']
        results.append(aligned)
    
    return pd.DataFrame(results)

print("  分析 QUIET→TD 事件...")
td_window = event_study(events_td, mf_agg)
print(f"  有效事件: {len(td_window)}")

print("  分析 QUIET→TU 事件...")
tu_window = event_study(events_tu, mf_agg)
print(f"  有效事件: {len(tu_window)}")

# ── 4. Summary statistics ──
print("\n" + "=" * 60)
print("结果摘要: QUIET→TD 前资金流模式")
print("=" * 60)

def summarize_window(df, label, cols=['super_large_net_inflow', 'small_net_inflow', 'inst_retail_divergence']):
    """对选择的时间点计算均值"""
    result = {'event_type': label}
    for col in cols:
        for offset in [-10, -7, -5, -3, -1, 0, 1, 3, 5]:
            key = f'{col}_T{offset:+d}'
            vals = df[key].dropna() / 1e6  # convert to millions
            if len(vals) > 0:
                result[f'{col}_T{offset:+d}_mean'] = vals.mean()
                result[f'{col}_T{offset:+d}_std'] = vals.std()
                # % positive (institutional buying)
                result[f'{col}_T{offset:+d}_pct_pos'] = (vals > 0).mean()
    return result

td_summary = summarize_window(td_window, 'QUIET→TD')
tu_summary = summarize_window(tu_window, 'QUIET→TU')

def print_summary(s):
    print(f"\n【{s['event_type']}】")
    for col in ['super_large_net_inflow', 'small_net_inflow', 'inst_retail_divergence']:
        print(f"\n  {col}:")
        print(f"    {'offset':>6s} | {'mean(M)':>10s} | {'std(M)':>10s} | {'%pos':>6s}")
        for offset in [-10, -7, -5, -3, -1, 0, 3]:
            key_mean = f'{col}_T{offset:+d}_mean'
            key_std = f'{col}_T{offset:+d}_std'
            key_pct = f'{col}_T{offset:+d}_pct_pos'
            if key_mean in s:
                print(f"    T{offset:+4d} | {s[key_mean]:>+10.1f} | {s[key_std]:>10.1f} | {s[key_pct]:>6.1%}")

print_summary(td_summary)
print_summary(tu_summary)

# ── 5. Key question: Does flow lead price? ──
print("\n" + "=" * 60)
print("关键问题: 资金流领先 Price Position 多少天？")
print("=" * 60)

for label, df_events in [('QUIET→TD', events_td), ('QUIET→TU', events_tu)]:
    print(f"\n【{label}】")
    # At T=0, what's the price position and super_large flow?
    # Find the first negative super_large flow day before T=0
    flow_leads = []
    for _, evt in df_events.iterrows():
        t0 = evt['date']
        pos_at_zero = evt['price_position']
        # Scan backwards to find when super_large turned negative
        first_neg_day = None
        for offset in range(-10, 0):
            d = t0 + timedelta(days=offset)
            row = merged[merged['date']==d]
            if len(row) > 0 and row['super_large_net_inflow'].values[0] < 0:
                first_neg_day = offset
                break
        flow_leads.append({
            'event_date': t0,
            'price_pos_at_T0': pos_at_zero,
            'first_super_large_neg_day': first_neg_day,
        })
    
    flow_df = pd.DataFrame(flow_leads)
    has_lead = flow_df['first_super_large_neg_day'].notna()
    print(f"  事件数: {len(flow_df)}")
    print(f"  T-10 到 T-1 内出现 super_large 净流出的: {has_lead.sum()} / {len(flow_df)} ({has_lead.mean()*100:.0f}%)")
    if has_lead.any():
        print(f"  平均领先天数: {flow_df[has_lead]['first_super_large_neg_day'].mean():.1f} 天")
        print(f"  领先分布: {flow_df[has_lead]['first_super_large_neg_day'].value_counts().sort_index().to_dict()}")

# ── 6. Save results ──
print("\n" + "=" * 60)
print("保存结果")
print("=" * 60)

td_window.to_csv(f'{OUTPUT_DIR}/event_study_td.csv', index=False)
tu_window.to_csv(f'{OUTPUT_DIR}/event_study_tu.csv', index=False)

summary = {
    'analysis': '资金流分歧 → Regime 转移 事件分析',
    'money_flow_range': f"{mf_agg['date'].min().strftime('%Y-%m-%d')} → {mf_agg['date'].max().strftime('%Y-%m-%d')}",
    'money_flow_days': len(mf_agg),
    'n_td_events_in_range': len(events_td),
    'n_tu_events_in_range': len(events_tu),
}
with open(f'{OUTPUT_DIR}/summary.json', 'w') as f:
    json.dump(summary, f, indent=2)

print(f"  事件窗口 CSV → {OUTPUT_DIR}/event_study_td.csv / _tu.csv")
print(f"  摘要 JSON → {OUTPUT_DIR}/summary.json")
print(f"  缓存日度序列 → {CACHE_CSV}")
print()
print("完成! ✅")
