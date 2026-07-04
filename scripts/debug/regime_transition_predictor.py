#!/usr/bin/env python3
"""
体制转换预测信号分析

将资金流数据与体制标签合并，量化资金流背离作为 QUIET→TD 转换预测因子的作用。
产生具体的可落地的指标：精度、召回率、Sharpe。

数据源:
  - money_flow_daily_agg.csv (1571 天)
  - csi300_regime_data.csv (2041 天，含 next_regime)
  - event_study_td.csv / tu.csv (77 个已知事件)

方法论:
  1. 滚动 z-score 归一化资金流（解决 2025.10 结构性断裂）
  2. 定义基准事实：QUIET→NEXT_REGIME_TRANSITIONING_DOWN
  3. 测试多个阈值/窗口下的预测力
  4. 构建简单策略：信号触发时减少暴露
"""

import os, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

PROJ = Path('/Users/fengzhi/Downloads/git2/analysis_v2')
CACHE = PROJ / 'data_cache'
OUTPUT = CACHE / 'temp/research/regime_transition_predictor'
OUTPUT.mkdir(parents=True, exist_ok=True)

# ── 1. 加载数据 ──
print("=" * 70)
print("体制转换预测信号分析")
print("=" * 70)

mf = pd.read_csv(CACHE / 'temp/research/flow_regime_analysis/money_flow_daily_agg.csv', parse_dates=['date'])
reg = pd.read_csv(CACHE / 'temp/research/phase0_q3/csi300_regime_data.csv', parse_dates=['date'])

print(f"\n  资金流数据: {len(mf)} days [{mf.date.min().date()} → {mf.date.max().date()}]")
print(f"  体制数据:   {len(reg)} days [{reg.date.min().date()} → {reg.date.max().date()}]")

# ── 2. 合并数据 ──
df = reg.merge(mf, on='date', how='inner')
print(f"  合并后:     {len(df)} days")

# Only keep rows with valid regime + flow data
df = df[df['regime'].notna() & df['super_large_net_inflow'].notna()].copy()
print(f"  有效行:     {len(df)} days")

# ── 3. 滚动 z-score 归一化 ──
# Use expanding window for first 63 days, then rolling 63d
ROLLING_WINDOW = 63  # ~3 months
df['sl_zscore'] = np.nan
df['sl_ma63'] = df['super_large_net_inflow'].rolling(ROLLING_WINDOW, min_periods=21).mean()
df['sl_std63'] = df['super_large_net_inflow'].rolling(ROLLING_WINDOW, min_periods=21).std(ddof=0)
mask = df['sl_std63'] > 0
df.loc[mask, 'sl_zscore'] = (df.loc[mask, 'super_large_net_inflow'] - df.loc[mask, 'sl_ma63']) / df.loc[mask, 'sl_std63']

# Also z-score the 3-day average
df['sl_3d'] = df['super_large_net_inflow'].rolling(3, min_periods=2).mean()
df['sl_3d_zscore'] = np.nan
df['sl_3d_ma63'] = df['sl_3d'].rolling(ROLLING_WINDOW, min_periods=21).mean()
df['sl_3d_std63'] = df['sl_3d'].rolling(ROLLING_WINDOW, min_periods=21).std(ddof=0)
mask3 = df['sl_3d_std63'] > 0
df.loc[mask3, 'sl_3d_zscore'] = (df.loc[mask3, 'sl_3d'] - df.loc[mask3, 'sl_3d_ma63']) / df.loc[mask3, 'sl_3d_std63']

# ── 4. 定义预测目标 ──
# We want to predict: will the regime transition to TRENDING_DOWN in N days?
for horizon in [1, 3, 5]:
    col = f'td_in_{horizon}d'
    df[col] = df['regime'].shift(-horizon).apply(
        lambda x: 1 if isinstance(x, str) and x == 'TRENDING_DOWN' else (
            0 if isinstance(x, str) else np.nan
        )
    )

# Also predict: QUIET→any_non_quiet transition (regime change in general)
quiet_to_down = (df['regime'] == 'QUIET') & (df['next_regime'] == 'TRENDING_DOWN')
df['quiet_to_down_tomorrow'] = quiet_to_down.astype(int)

# ── 5. 预测力分析 ──
print("\n" + "-" * 70)
print("A. 资金流 z-score vs TD 事件")
print("-" * 70)

# Compare z-score on days before TD events vs normal days
td_events_df = df[df['quiet_to_down_tomorrow'] == 1].copy()
non_td_df = df[(df['regime'] == 'QUIET') & (df['quiet_to_down_tomorrow'] == 0)].copy()

print(f"\n  TD 事件 (QUIET→TD tomorrow): {len(td_events_df)}")
print(f"  非 TD QUIET 日:             {len(non_td_df)}")
print()

for col, label in [('sl_zscore', '当日资金流 z-score'), 
                   ('sl_3d_zscore', '3日均值 z-score'),
                   ('price_position', '价格位置'),
                   ('ret_20d', '20日收益')]:
    td_vals = td_events_df[col].dropna()
    nt_vals = non_td_df[col].dropna()
    if len(td_vals) < 3 or len(nt_vals) < 3:
        continue
    from scipy.stats import mannwhitneyu
    stat, p = mannwhitneyu(td_vals, nt_vals, alternative='two-sided')
    print(f"  {label}")
    print(f"    TD前:    均值={td_vals.mean():>8.3f}  中位数={td_vals.median():>8.3f}  n={len(td_vals)}")
    print(f"    非TD:    均值={nt_vals.mean():>8.3f}  中位数={nt_vals.median():>8.3f}  n={len(nt_vals)}")
    print(f"    MW U检验 p={p:.4f}" + (" ***" if p < 0.01 else " **" if p < 0.05 else " *" if p < 0.1 else ""))
    print()

# ── 6. 阈值信号测试 ──
print("-" * 70)
print("B. 阈值信号预测 QUIET→TD")
print("-" * 70)

# Only evaluate on QUIET days (no point predicting TD when already in TRENDING_DOWN)
quiet_df = df[df['regime'] == 'QUIET'].copy()
n_quiet = len(quiet_df)
n_td = quiet_df['quiet_to_down_tomorrow'].sum()
n_td_preventable = n_td  # these are the events we want to predict

print(f"\n  基准: QUIET 日共 {n_quiet} 天, 其中 {n_td} 天次日转为 TD ({n_td/max(n_quiet,1)*100:.1f}%)")
print()

# Test signals
signals = {
    'SL_z < -1.5': ('sl_zscore', lambda x: x < -1.5),
    'SL_z < -1.0': ('sl_zscore', lambda x: x < -1.0),
    'SL_z < -0.8': ('sl_zscore', lambda x: x < -0.8),
    'SL_z < -0.5': ('sl_zscore', lambda x: x < -0.5),
    'SL_3d_z < -1.0': ('sl_3d_zscore', lambda x: x < -1.0),
    'SL_3d_z < -0.8': ('sl_3d_zscore', lambda x: x < -0.8),
    'SL_3d_z < -0.5': ('sl_3d_zscore', lambda x: x < -0.5),
    'price_pos < 0.262': ('price_position', lambda x: x < 0.262),
    'price_pos < 0.30': ('price_position', lambda x: x < 0.30),
    'ret_20d < -0.015': ('ret_20d', lambda x: x < -0.015),
    'ret_20d < -0.02': ('ret_20d', lambda x: x < -0.02),
    'ret_20d < -0.025': ('ret_20d', lambda x: x < -0.025),
}

results_list = []
for name, (col, fn) in signals.items():
    triggered = quiet_df[quiet_df[col].apply(lambda x: fn(x) if not pd.isna(x) else False)]
    if len(triggered) < 2:
        continue
    
    # True positives: signaled AND actually TD next day
    tp = triggered['quiet_to_down_tomorrow'].sum()
    n_trig = len(triggered)
    
    # Precision: P(TD | signal)
    precision = tp / n_trig if n_trig > 0 else 0
    
    # Recall: P(signal | TD)
    recall = tp / n_td if n_td > 0 else 0
    
    # F1
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    # False positives per year (annualized false alarm rate)
    n_fp = n_trig - tp
    years = n_quiet / 242
    fp_rate = n_fp / years if years > 0 else 0
    
    results_list.append({
        'signal': name, 'n_trig': n_trig, 'tp': tp,
        'precision': precision, 'recall': recall, 'f1': f1,
        'fp_per_year': fp_rate
    })

# Print results sorted by F1
results_df = pd.DataFrame(results_list).sort_values('f1', ascending=False)
print(f"{'信号':<30s} {'触发':>5s} {'TP':>4s} | {'精度':>7s} {'召回':>7s} {'F1':>5s} {'FP/年':>8s}")
print("  " + "-" * 70)
for _, r in results_df.iterrows():
    print(f"  {r['signal']:<30s} {r['n_trig']:>5d} {r['tp']:>4d} | {r['precision']:>6.1%} {r['recall']:>6.1%} {r['f1']:>5.3f} {r['fp_per_year']:>8.0f}")

# ── 7. 组合信号 ──
print("\n" + "-" * 70)
print("C. 组合信号 Ensemble")
print("-" * 70)

def ensemble_prob(row):
    """输出 0-1 概率分数"""
    score = 0.0
    
    # Flow signal (leading)
    sl_z = row.get('sl_3d_zscore', 0)
    if not pd.isna(sl_z):
        if sl_z < -1.5: score += 0.30
        elif sl_z < -1.0: score += 0.20
        elif sl_z < -0.8: score += 0.15
        elif sl_z < -0.5: score += 0.10
    
    # Price position (current state)
    pp = row.get('price_position', 0.5)
    if not pd.isna(pp):
        if pp < 0.10: score += 0.30
        elif pp < 0.20: score += 0.20
        elif pp < 0.30: score += 0.15
        elif pp <= 0.40: score += 0.10
    
    # Ret 20d (confirming)
    r = row.get('ret_20d', 0)
    if not pd.isna(r):
        if r < -0.030: score += 0.25
        elif r < -0.020: score += 0.15
        elif r < -0.015: score += 0.10
    
    return min(score, 1.0)

quiet_df['ensemble'] = quiet_df.apply(ensemble_prob, axis=1)

for thresh in np.arange(0.0, 1.05, 0.10):
    triggered = quiet_df[quiet_df['ensemble'] >= thresh]
    not_trig = quiet_df[quiet_df['ensemble'] < thresh]
    if len(triggered) < 3:
        continue
    tp = triggered['quiet_to_down_tomorrow'].sum()
    n_trig = len(triggered)
    precision = tp / n_trig
    recall = tp / n_td if n_td > 0 else 0
    fp_year = (n_trig - tp) / (n_quiet / 242)
    print(f"  ensemble >= {thresh:.1f}: 触发{n_trig:>4d} | 精度={precision:>6.1%} 召回={recall:>6.1%} FP/年={fp_year:>5.0f}")

# Best ensemble threshold (maximize F1)
best_f1, best_th, best_pr, best_re = 0, 0, 0, 0
for thresh in np.arange(0.0, 1.05, 0.05):
    triggered = quiet_df[quiet_df['ensemble'] >= thresh]
    if len(triggered) < 3: continue
    tp = triggered['quiet_to_down_tomorrow'].sum()
    n_trig = len(triggered)
    precision = tp / n_trig
    recall = tp / n_td if n_td > 0 else 0
    f1 = 2*precision*recall/(precision+recall) if precision+recall > 0 else 0
    if f1 > best_f1:
        best_f1, best_th, best_pr, best_re = f1, thresh, precision, recall

print(f"\n  最佳组合阈值: ensemble >= {best_th:.2f} (F1={best_f1:.3f}, 精度={best_pr:.1%}, 召回={best_re:.1%})")

# ── 8. 简单策略回测 ──
print("\n" + "-" * 70)
print("D. 基于预测信号的支持策略回测")
print("-" * 70)

# Strategy: When signal triggers (ensemble >= best_th), reduce exposure by 50% next day
# Compare to buy-hold baseline

# Build the strategy
df['strategy_exposure'] = 1.0  # default: full exposure
df['signal_triggered'] = df.apply(
    lambda r: 1 if not pd.isna(r.get('ensemble', np.nan)) and r['ensemble'] >= best_th else 0,
    axis=1
)

# Signal triggers → reduce exposure next day
# Exposure: 0.5 when signal active, 1.0 otherwise
# Hold reduced for 3 days after signal
hold_days = 3
df['exposure'] = 1.0

# Apply signal with hold period
signal_active = 0
for i in range(len(df)):
    if signal_active > 0:
        df.loc[df.index[i], 'exposure'] = 0.5
        signal_active -= 1
    if i < len(df)-1 and df.iloc[i]['signal_triggered']:
        signal_active = hold_days  # reduce for next 3 days

# Calculate returns
df['hs300_ret'] = df['return']
df['strat_ret'] = df['hs300_ret'] * df['exposure']
df['daily_diff'] = df['strat_ret'] - df['hs300_ret']

# Only evaluate on days with valid returns
valid = df['hs300_ret'].notna() & (df['hs300_ret'] != 0)
backtest = df[valid].copy()
n_years = len(backtest) / 242

# Baseline (buy-hold)
bh_ann = backtest['hs300_ret'].mean() * 242
bh_vol = backtest['hs300_ret'].std() * np.sqrt(242)
bh_sharpe = bh_ann / bh_vol if bh_vol > 0 else 0

# Strategy
st_ann = backtest['strat_ret'].mean() * 242
st_vol = backtest['strat_ret'].std() * np.sqrt(242)
st_sharpe = st_ann / st_vol if st_vol > 0 else 0

# Max drawdown
def max_dd(series):
    cum = (1 + series.fillna(0)).cumprod()
    peak = cum.expanding().max()
    dd = (cum - peak) / peak
    return dd.min()

bh_dd = max_dd(backtest['hs300_ret'])
st_dd = max_dd(backtest['strat_ret'])

# Win rate (days where strategy outperforms)
win_rate = (backtest['daily_diff'] > 0).mean()

print(f"\n  回测期: {len(backtest)} 天 ({n_years:.1f}年)")
print(f"  信号触发天数: {(df['signal_triggered']==1).sum()} ({df['signal_triggered'].mean()*100:.1f}%)")
print(f"  信号持有期: {hold_days} 天")
print(f"  减仓至: 50%")
print()
print(f"{'指标':<20s} {'持有':>10s} {'策略':>10s} {'改善':>10s}")
print("  " + "-" * 50)
print(f"{'年化收益':<20s} {bh_ann*100:>9.1f}% {st_ann*100:>9.1f}% {(st_ann-bh_ann)*100:>+9.1f}%")
print(f"{'年化波动':<20s} {bh_vol*100:>9.1f}% {st_vol*100:>9.1f}% {(st_vol-bh_vol)*100:>+9.1f}%")
print(f"{'夏普比率':<20s} {bh_sharpe:>10.3f} {st_sharpe:>10.3f} {(st_sharpe-bh_sharpe):>+10.3f}")
print(f"{'最大回撤':<20s} {bh_dd*100:>9.1f}% {st_dd*100:>9.1f}% {(st_dd-bh_dd)*100:>+9.1f}%")
print(f"{'日胜率':<20s} {'':>10s} {win_rate:>9.1%}")

# ── 9. 分年表现 ──
print("\n" + "-" * 70)
print("E. 分年表现")
print("-" * 70)

df['year'] = df['date'].dt.year
valid_yearly = df[valid].copy()
for yr in sorted(valid_yearly['year'].unique()):
    y = valid_yearly[valid_yearly['year']==yr]
    if len(y) < 20: continue
    bh_a = y['hs300_ret'].mean() * 242
    bh_s = y['hs300_ret'].std() * np.sqrt(242)
    bh_sh = bh_a / bh_s if bh_s > 0 else 0
    st_a = y['strat_ret'].mean() * 242
    st_s = y['strat_ret'].std() * np.sqrt(242)
    st_sh = st_a / st_s if st_s > 0 else 0
    n_sig = y['signal_triggered'].sum()
    print(f"  {yr}: 持有Sharpe={bh_sh:+.3f} → 策略Sharpe={st_sh:+.3f} (Δ={st_sh-bh_sh:+.3f}) 信号{n_sig}天")

# ── 10. 保存结果 ──
results = {
    'n_quiet_days': n_quiet,
    'n_td_events': n_td,
    'td_baseline_rate': round(n_td / max(n_quiet, 1) * 100, 2),
    'best_single_signal': str(results_df.iloc[0]['signal']) if len(results_df) > 0 else 'none',
    'best_single_precision': round(float(results_df.iloc[0]['precision']), 3) if len(results_df) > 0 else 0,
    'best_single_recall': round(float(results_df.iloc[0]['recall']), 3) if len(results_df) > 0 else 0,
    'best_single_f1': round(float(results_df.iloc[0]['f1']), 3) if len(results_df) > 0 else 0,
    'ensemble_best_threshold': round(float(best_th), 2),
    'ensemble_precision': round(float(best_pr), 3),
    'ensemble_recall': round(float(best_re), 3),
    'ensemble_f1': round(float(best_f1), 3),
    'strategy': {
        'baseline_sharpe': round(float(bh_sharpe), 3),
        'strategy_sharpe': round(float(st_sharpe), 3),
        'sharpe_improvement': round(float(st_sharpe - bh_sharpe), 3),
        'baseline_ann_ret': round(float(bh_ann), 4),
        'strategy_ann_ret': round(float(st_ann), 4),
        'baseline_max_dd': round(float(bh_dd), 4),
        'strategy_max_dd': round(float(st_dd), 4),
        'baseline_ann_vol': round(float(bh_vol), 4),
        'strategy_ann_vol': round(float(st_vol), 4),
    },
    'hold_days': hold_days,
    'exposure_on_signal': 0.5,
}

with open(OUTPUT / 'result.json', 'w') as f:
    json.dump(results, f, indent=2, ensure_ascii=False, cls=None)
print(f"\n  结果已保存: {OUTPUT}")

# Also save the full backtest data
important_cols = ['date', 'return', 'regime', 'sl_zscore', 'sl_3d_zscore', 
                  'price_position', 'ret_20d', 'quiet_to_down_tomorrow',
                  'ensemble', 'signal_triggered', 'exposure', 'hs300_ret', 
                  'strat_ret', 'daily_diff']
save_cols = [c for c in important_cols if c in df.columns]
backtest_out = df[save_cols].copy()
backtest_out.to_parquet(OUTPUT / 'backtest_data.parquet', index=False)
print(f"  回测数据已保存: {OUTPUT}/backtest_data.parquet")
print(f"  Done ✅")
