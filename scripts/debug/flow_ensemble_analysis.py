#!/usr/bin/env python3
"""
资金流 × 信号 Ensemble 预测能力分析

将已有的事件研究数据 + P1/P5/P2 信号对接,
回答核心问题: 资金流背离能否显著提升 QUIET→TD 预测精度

跑在已有的 event_study 数据上 (不需要完整数据集)
"""

import os, warnings, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

PROJ = Path('/Users/fengzhi/Downloads/git2/analysis_v2')
CACHE = PROJ / 'data_cache'
OUTPUT = CACHE / 'temp/research/flow_ensemble_analysis'
OUTPUT.mkdir(parents=True, exist_ok=True)

# ── 1. Load event study data ──
print("=" * 70)
print("资金流 × 信号 Ensemble 预测能力分析")
print("=" * 70)

td_df = pd.read_csv(
    CACHE / 'temp/research/flow_regime_analysis/event_study_td.csv',
    parse_dates=['event_date']
)
tu_df = pd.read_csv(
    CACHE / 'temp/research/flow_regime_analysis/event_study_tu.csv',
    parse_dates=['event_date']
)
print(f"\n  加载 TD 事件: {len(td_df)} 个")
print(f"  加载 TU 事件: {len(tu_df)} 个")

# ── 2. Compute divergence signal from raw data ──
def compute_divergence_signal(df, label, window_days=3, z_window=40):
    """从事件研究数据中提取资金流背离信号。
    
    计算逻辑:
    1. super_large_net_inflow 的 T-{window_days} 均值
    2. 与全样本 z-score 对比, 确认是否处于低分位
    3. premium_pct 是否处于高分位 (溢价率不便宜)
    """
    results = []
    
    for _, row in df.iterrows():
        # 检查 T-3 到 T-1 的 super_large 列是否存在
        cols_3 = [f'super_large_net_inflow_T-{d}' for d in [3, 2, 1]]
        cols_5 = [f'super_large_net_inflow_T-{d}' for d in [5, 4, 3, 2, 1]]
        
        values_3 = [row.get(c, np.nan) for c in cols_3]
        values_5 = [row.get(c, np.nan) for c in cols_5]
        
        sl_3d = np.nanmean(values_3) if not all(np.isnan(v) for v in values_3) else np.nan
        sl_5d = np.nanmean(values_5) if not all(np.isnan(v) for v in values_5) else np.nan
        
        # Flow z-score (用当日值 vs 全样本均值)
        # 先看 inst_share 是否下降 (机构参与度降低)
        inst_t3_names = [f'inst_share_T-{d}' for d in [3, 2, 1]]
        inst_t5_names = [f'inst_share_T-{d}' for d in [5, 4, 3, 2, 1]]
        inst_t3 = np.nanmean([row.get(c, np.nan) for c in inst_t3_names])
        inst_t5 = np.nanmean([row.get(c, np.nan) for c in inst_t5_names])
        
        # price_position (P5 signal)
        price_pos = row.get('price_position', np.nan)
        
        # ret_20d
        ret_20d = row.get('ret_20d', np.nan)
        
        results.append({
            'event_date': row['event_date'],
            'label': label,
            'sl_3d': sl_3d,
            'sl_5d': sl_5d,
            'inst_share_t3': inst_t3,
            'inst_share_t5': inst_t5,
            'price_position': price_pos,
            'ret_20d': ret_20d,
        })
    
    return pd.DataFrame(results)


td_signals = compute_divergence_signal(td_df, 'TD')
tu_signals = compute_divergence_signal(tu_df, 'TU')

# ── 3. Merge TD and TU for comparison ──
all_events = pd.concat([td_signals, tu_signals], ignore_index=True)
print(f"\n  合并事件: {len(all_events)} 个\n")

# ── 4. Comparative analysis ──
print("\n" + "-" * 70)
print("A. 事件前资金流对比 (TD vs TU)")
print("-" * 70)

for col, label in [('sl_3d', '超大单净流入(T-3~T-1均值)'), 
                   ('sl_5d', '超大单净流入(T-5~T-1均值)'),
                   ('inst_share_t3', '机构参与度(T-3均值)'),
                   ('inst_share_t5', '机构参与度(T-5均值)')]:
    td_vals = td_signals[col].dropna()
    tu_vals = tu_signals[col].dropna()
    print(f"\n  {label}")
    print(f"    TD事件前: 均值={td_vals.mean():>12,.0f}  中位数={td_vals.median():>12,.0f}  n={len(td_vals)}")
    print(f"    TU事件前: 均值={tu_vals.mean():>12,.0f}  中位数={tu_vals.median():>12,.0f}  n={len(tu_vals)}")
    # Divergence ratio
    if abs(tu_vals.mean()) > 0 and abs(td_vals.mean()) > 0:
        ratio = td_vals.mean() / tu_vals.mean() if tu_vals.mean() != 0 else np.nan
        print(f"    分歧比(TD/TU): {ratio:.3f}")
    # Effect size
    from scipy.stats import mannwhitneyu
    if len(td_vals) >= 3 and len(tu_vals) >= 3:
        stat, p = mannwhitneyu(td_vals, tu_vals, alternative='two-sided')
        print(f"    MW U检验 p={p:.4f}" + (" ***" if p < 0.01 else " **" if p < 0.05 else " *" if p < 0.1 else ""))

# ── 5. Signal threshold analysis ──
print("\n" + "-" * 70)
print("B. 阈值信号预测能力")
print("-" * 70)

# Define thresholds
thresholds = {
    'SL_3d < 0 (机构净卖出)': ('sl_3d', lambda x: x < 0),
    'SL_5d < 0 (机构净卖出)': ('sl_5d', lambda x: x < 0),
    'price_pos < 0.262 (P5)': ('price_position', lambda x: x < 0.262),
    'ret_20d < -0.015': ('ret_20d', lambda x: x < -0.015),
    'ret_20d < -0.02': ('ret_20d', lambda x: x < -0.02),
    'ret_20d < -0.025': ('ret_20d', lambda x: x < -0.025),
}

# For each threshold, compute:
# P(event type | signal triggered)
# For TD: P(TD | signal=1), P(TD | signal=0)
# For TU: P(TU | signal=1), P(TU | signal=0)

print(f"\n  {'阈值':<30s} | {'触发n':>5s} | {'P(TD|1)':>8s} | {'P(TU|1)':>8s} | {'浓缩比':>7s}")
print("  " + "-" * 70)

for name, (col, fn) in thresholds.items():
    triggered = all_events[all_events[col].apply(lambda x: fn(x) if not pd.isna(x) else False)]
    if len(triggered) < 3:
        continue
    p_td = (triggered['label'] == 'TD').mean() * 100
    p_tu = (triggered['label'] == 'TU').mean() * 100
    # Baseline (无信号时)
    not_trig = all_events[~all_events[col].apply(lambda x: fn(x) if not pd.isna(x) else True)]
    if len(not_trig) >= 3:
        p_td_base = (not_trig['label'] == 'TD').mean() * 100
        ratio = p_td / p_td_base if p_td_base > 0 else 0
    else:
        p_td_base = 0
        ratio = 0
    print(f"  {name:<30s} | {len(triggered):>5d} | {p_td:>7.1f}% | {p_tu:>7.1f}% | {ratio:>6.2f}x")

# ── 6. Ensemble signal ──
print("\n" + "-" * 70)
print("C. 多信号Ensemble预测能力")
print("-" * 70)

def ensemble_score(row):
    """组合评分: 分数越高 → 越倾向TD"""
    score = 0.0
    
    # P1: ret_20d signal
    r = row.get('ret_20d', 0)
    if not pd.isna(r):
        if r < -0.025: score += 2
        elif r < -0.020: score += 1.5
        elif r < -0.015: score += 1
        elif r < -0.010: score += 0.5
    
    # P5: price_position
    p = row.get('price_position', 0.5)
    if not pd.isna(p):
        if p < 0.10: score += 2
        elif p < 0.262: score += 1.5
        elif p < 0.40: score += 1
    
    # P6: 机构资金流背离
    sl = row.get('sl_3d', 0)
    if not pd.isna(sl):
        if sl < -50000000: score += 2      # -5000万
        elif sl < -20000000: score += 1.5   # -2000万
        elif sl < 0: score += 1
        elif sl > 50000000: score -= 1      # 机构在买入 → 看多
    
    return score

all_events['ensemble'] = all_events.apply(ensemble_score, axis=1)

for score_thresh in range(0, 7):
    triggered = all_events[all_events['ensemble'] >= score_thresh]
    not_trig = all_events[all_events['ensemble'] < score_thresh]
    if len(triggered) < 2 or len(not_trig) < 2:
        continue
    p_td = (triggered['label'] == 'TD').mean() * 100
    p_td_base = (not_trig['label'] == 'TD').mean() * 100
    ratio = p_td / p_td_base if p_td_base > 0 else float('inf')
    print(f"  ensemble >= {score_thresh}: 触发{len(triggered):>3d}次 | P(TD)={p_td:>5.1f}% | 基线={p_td_base:>5.1f}% | 浓缩比={ratio:>5.2f}x")

# ── 7. Best single vs ensemble comparison ──
print("\n" + "-" * 70)
print("D. 最佳单信号 vs Ensemble对比")
print("-" * 70)

# Best single: P5 (price_pos < 0.262 at the event day T)
p5_triggered = all_events[all_events['price_position'].apply(lambda x: not pd.isna(x) and x < 0.262)]
p5_p_td = (p5_triggered['label'] == 'TD').mean() * 100 if len(p5_triggered) > 0 else 0

print(f"\n  P5 (price_pos < 0.262): {len(p5_triggered)}次触发, P(TD)={p5_p_td:.1f}%")

# Best ensemble (score >= 4)
ens_triggered = all_events[all_events['ensemble'] >= 4]
ens_p_td = (ens_triggered['label'] == 'TD').mean() * 100 if len(ens_triggered) > 0 else 0
print(f"  Ensemble (score>=4, P1+P5+P6): {len(ens_triggered)}次触发, P(TD)={ens_p_td:.1f}%")

# Lift
if p5_p_td > 0 and ens_p_td > 0:
    print(f"  Ensemble提升 vs P5单信号: {ens_p_td/p5_p_td:.2f}x")
elif p5_p_td > 0 and ens_p_td <= 0:
    print("  Ensemble: 无效 (无语义提升)")
else:
    print("  Ensemble: 数据不足")

# ── 8. Full-page summary ──
print("\n" + "=" * 70)
print("核心结论")
print("=" * 70)

# Compute key numbers
td_sl_3d = td_signals['sl_3d'].dropna().mean() if len(td_signals) > 0 else 0
tu_sl_3d = tu_signals['sl_3d'].dropna().mean() if len(tu_signals) > 0 else 0

print(f"""
已知:
  TD事件前3天机构超大单均值: {td_sl_3d:>12,.0f}
  TU事件前3天机构超大单均值: {tu_sl_3d:>12,.0f}
  分歧比(TD/TU): {td_sl_3d/max(abs(tu_sl_3d), 1):.3f}

最佳单信号:
  P5 (price_pos < 0.262) → P(TD) = {p5_p_td:.1f}%  (触发{len(p5_triggered)}次/{len(all_events)}事件)

最佳Ensemble (P1+P5+P6):
  score >= 4  → P(TD) = {ens_p_td:.1f}%  (触发{len(ens_triggered)}次/{len(all_events)}事件)
""")

# ── 9. Save results ──
results = {
    'n_td_events': len(td_df),
    'n_tu_events': len(tu_df),
    'td_sl_3d_mean': round(float(td_sl_3d), 2),
    'tu_sl_3d_mean': round(float(tu_sl_3d), 2),
    'p5_p_td': round(float(p5_p_td), 2),
    'ensemble_p_td': round(float(ens_p_td), 2),
    'single_best': 'P5',
    'ensemble_best': 'ensemble >= 4',
    'improvement_ratio': round(float(ens_p_td / max(p5_p_td, 1)), 2),
}
with open(OUTPUT / 'result.json', 'w') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

all_events.to_parquet(OUTPUT / 'events_with_scores.parquet', index=False)

print(f"  结果已保存到: {OUTPUT}")
print(f"  Done ✅")
