"""
1. 因子相关性 + 冗余合并 + 多因子复合评分
2. Walk-Forward 滚动IC稳定性
"""
import pandas as pd, numpy as np, glob, os, time, sys, logging
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('adv_analysis')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analysis_v2.evaluation import QualityGate, FactorScorer, FactorSelector, create_tear_sheet, create_summary_table
from analysis_v2.evaluation.data import build_returns_panel
from analysis_v2.evaluation.scoring import get_grade

out = 'evaluation_results/advanced'
os.makedirs(out, exist_ok=True)

# ── Load data ──
logger.info("Loading data...")
all_d = []
for p in sorted(glob.glob('data_cache/market_data/daily/stock_daily/date=2025-0[5-9]*/data.parquet') +
                glob.glob('data_cache/market_data/daily/stock_daily/date=2025-1[0-2]*/data.parquet') +
                glob.glob('data_cache/market_data/daily/stock_daily/date=2026-0[1-4]*/data.parquet')):
    df = pd.read_parquet(p); df['date']=pd.to_datetime(df['date']); all_d.append(df)
daily = pd.concat(all_d, ignore_index=True).drop_duplicates(subset=['symbol','date'])
c = daily.pivot_table(index='date', columns='symbol', values='close').astype(float)
o = daily.pivot_table(index='date', columns='symbol', values='open').astype(float)
h = daily.pivot_table(index='date', columns='symbol', values='high').astype(float)
l = daily.pivot_table(index='date', columns='symbol', values='low').astype(float)
v = daily.pivot_table(index='date', columns='symbol', values='volume').astype(float)
a = daily.pivot_table(index='date', columns='symbol', values='amount').astype(float)
rets = c.pct_change().fillna(0)

# Load valuation
all_v = []
for p in sorted(glob.glob('data_cache/market_data/daily/stock_valuation/date=2025-0[5-9]*/data.parquet') +
                glob.glob('data_cache/market_data/daily/stock_valuation/date=2025-1[0-2]*/data.parquet') +
                glob.glob('data_cache/market_data/daily/stock_valuation/date=2026-0[1-4]*/data.parquet')):
    df = pd.read_parquet(p); df['date']=pd.to_datetime(df['date']); all_v.append(df)
val = pd.concat(all_v, ignore_index=True).drop_duplicates(subset=['symbol','date'])
pe = val.pivot_table(index='date', columns='symbol', values='pe_ratio').astype(float)
mc = val.pivot_table(index='date', columns='symbol', values='market_cap').astype(float)

top = mc.iloc[-1].dropna().sort_values(ascending=False).head(800).index
c = c[c.columns.intersection(top)]
v = v[v.columns.intersection(top)]
a = a[a.columns.intersection(top)]
pe = pe[pe.columns.intersection(top)]
mc = mc[mc.columns.intersection(top)]
rets = rets[rets.columns.intersection(top)]
logger.info(f"Data: {len(c)} days x {c.shape[1]} stocks")

# ── Compute 12 diverse factors (low correlation design) ──
logger.info("Computing diverse factors...")
rp = build_returns_panel(c, periods=[1])
qg = QualityGate({'min_periods': 10, 'groups': 5})

def all_factors():
    f = {}
    f['size'] = np.log(mc).fillna(0)
    f['vwap_rat'] = (c / (a / v.replace(0,np.nan)).replace(0,np.nan) - 1).fillna(0)
    f['ma20_bias'] = (c / c.rolling(20).mean() - 1).fillna(0)
    f['vol_20'] = rets.rolling(20, min_periods=10).std().fillna(0)
    f['skew_60'] = rets.rolling(60, min_periods=20).skew().fillna(0)
    f['kurt_60'] = rets.rolling(60, min_periods=20).kurt().fillna(0)
    f['dvol_20'] = (a / a.rolling(20,min_periods=10).mean()).fillna(0)
    f['vma_20'] = (v / v.rolling(20,min_periods=10).mean()).fillna(0)
    f['mom_20'] = c.pct_change(20).fillna(0)
    f['rsi_14'] = 100 - 100 / (1 + rets.where(rets>0,0).rolling(14).mean() / (-rets.where(rets<0,0)).rolling(14).mean().replace(0,np.nan))
    f['rsi_14'] = f['rsi_14'].fillna(50)
    f['body'] = (abs(c-o) / (h-l).replace(0,np.nan)).fillna(0)
    f['ep'] = (1.0 / pe.replace([np.inf,-np.inf,0],np.nan)).fillna(0)
    f['mf_net'] = (-rets * v).fillna(0)
    return f

factors = all_factors()
names = sorted(factors.keys())
logger.info(f"Computed {len(names)} factors: {names}")

# ── Evaluate each ──
results = {}
for name in names:
    fp = factors[name]
    if isinstance(fp, pd.Series): fp = fp.to_frame()
    fpc = fp.iloc[60:].dropna(axis=1, thresh=len(fp)//3)
    if fpc.shape[1] < 50: continue
    rpa = {1: rp[1].reindex(index=fpc.index, columns=fpc.columns)}
    try:
        r = qg.validate_factor(fpc, rpa, factor_name=name)
        results[name] = r
    except Exception as e:
        logger.warning(f'{name}: {e}')

# ── 1. Correlation matrix ──
logger.info("Computing factor correlation matrix...")
# Build daily IC series for each factor
ic_series = {}
for name, r in results.items():
    ic_series[name] = r.ic_analysis.rolling_ic

ic_df = pd.DataFrame(ic_series)
corr_matrix = ic_df.corr(method='spearman')

# Print correlation matrix
print('\n' + '=' * 60)
print('FACTOR IC CORRELATION MATRIX')
print('=' * 60)
print(corr_matrix.round(3).to_string())

# Find redundant groups (|r| > 0.7)
print('\n' + '=' * 60)
print('REDUNDANT FACTOR GROUPS (|r| > 0.7)')
print('=' * 60)
seen = set()
for i, n1 in enumerate(names):
    for j, n2 in enumerate(names):
        if n1 >= n2: continue
        if n1 not in corr_matrix.index or n2 not in corr_matrix.columns: continue
        r_val = corr_matrix.loc[n1, n2]
        if abs(r_val) > 0.7:
            print(f'  {n1:12s} ~ {n2:12s}  r={r_val:.3f}')
            seen.add(n1); seen.add(n2)

# ── 2. Multi-factor composite ──
logger.info("Building multi-factor composites...")
# Pick factors with IC > 1 AND |r| < 0.5 with other selected factors
selected = []
for name in sorted(results.keys()):
    ic = results[name].ic_analysis.ic_mean
    if abs(ic) < 0.01: continue
    redundant = False
    for s in selected:
        if name in corr_matrix.index and s in corr_matrix.columns:
            r_val = abs(corr_matrix.loc[name, s])
            if r_val > 0.5:
                redundant = True
                break
    if not redundant:
        selected.append(name)

logger.info(f"Selected {len(selected)} low-correlation factors: {selected}")

# Build composite signals
fp60 = pd.concat({name: factors[name] for name in selected}, axis=1)
if isinstance(fp60.columns, pd.MultiIndex):
    fp60.columns = fp60.columns.droplevel(0)
else:
    pass

# Build composites (cross-sectional z-score: per date, across stocks)
def cross_sectional_zscore(df):
    """Z-score normalize a DataFrame(date x stock) cross-sectionally"""
    mean = df.mean(axis=1)
    std = df.std(axis=1).replace(0, np.nan)
    return df.subtract(mean, axis=0).div(std, axis=0).fillna(0)

composites = {}
# Equal-weight z-score
z_sum = None
for name in selected:
    fp = factors[name]
    if isinstance(fp, pd.DataFrame):
        z = cross_sectional_zscore(fp)
    else:
        fp = fp.to_frame()
        z = cross_sectional_zscore(fp)
    if z_sum is None:
        z_sum = z.copy()
    else:
        common_dates = z_sum.index.intersection(z.index)
        common_cols = z_sum.columns.intersection(z.columns)
        if len(common_dates) < 10 or len(common_cols) < 10:
            continue
        z_sum = z_sum.loc[common_dates, common_cols]
        z = z.loc[common_dates, common_cols]
        z_sum += z
z_ew = z_sum / len(selected)
composites['ew_zscore'] = z_ew

# ICIR-weight z-score
z_weighted = None
total_w = 0
ir_weights = {}
for name in selected:
    if name in results:
        ir = abs(results[name].ic_analysis.ic_ir)
        if not np.isnan(ir) and ir > 0:
            ir_weights[name] = ir
            total_w += ir
if total_w > 0:
    for name, w in ir_weights.items():
        fp = factors[name]
        z = cross_sectional_zscore(fp if isinstance(fp, pd.DataFrame) else fp.to_frame())
        z *= w
        if z_weighted is None:
            z_weighted = z
        else:
            cd = z_weighted.index.intersection(z.index)
            cc = z_weighted.columns.intersection(z.columns)
            if len(cd) < 10 or len(cc) < 10: continue
            z_weighted = z_weighted.loc[cd, cc]
            z = z.loc[cd, cc]
            z_weighted += z
    composites['icir_zscore'] = z_weighted / total_w

# Top3 only (pick 3 with highest IC)
top3 = sorted(selected, key=lambda n: abs(results[n].ic_analysis.ic_mean) if n in results else 0, reverse=True)[:3]
logger.info(f"Top 3 factors: {top3}")
z_t3 = None
for name in top3:
    fp = factors[name]
    z = cross_sectional_zscore(fp if isinstance(fp, pd.DataFrame) else fp.to_frame())
    if z_t3 is None:
        z_t3 = z
    else:
        cd = z_t3.index.intersection(z.index)
        cc = z_t3.columns.intersection(z.columns)
        if len(cd) < 10 or len(cc) < 10: continue
        z_t3 = z_t3.loc[cd, cc]
        z = z.loc[cd, cc]
        z_t3 += z
composites['top3_zscore'] = z_t3 / len(top3)

# Evaluate composites
for comp_name, comp_df in composites.items():
    fpc = comp_df.iloc[10:].dropna(axis=1, thresh=len(comp_df)//3)
    if fpc.shape[1] < 50 or len(fpc) < 20:
        logger.warning(f'{comp_name}: too few stocks ({fpc.shape[1]})')
        continue
    rpa = {1: rp[1].reindex(index=fpc.index, columns=fpc.columns)}
    try:
        r = qg.validate_factor(fpc, rpa, factor_name=comp_name)
        results[comp_name] = r
    except Exception as e:
        logger.warning(f'Composite {comp_name}: {e}')

# ── 3. Print final ranking ──
print('\n' + '=' * 60)
print('FINAL RANKING (Individual + Composite)')
print('=' * 60)
all_scores = FactorScorer().score_batch({k: v for k, v in results.items()})
cols = ['factor_name','total_score','grade','ic','ir','spread','stability','capacity']
avail = [c for c in cols if c in all_scores.columns]
print(all_scores[avail].to_string())

# ── 4. Walk-Forward stability ──
print('\n' + '=' * 60)
print('WALK-FORWARD IC STABILITY (60-day windows)')
print('=' * 60)

# For each factor, compute rolling IC across 60-day windows
wf_results = {}
for name, r in results.items():
    ic_s = r.ic_analysis.rolling_ic
    if len(ic_s) < 120: continue
    windows = []
    window_size = 60
    step = 20
    for i in range(0, len(ic_s) - window_size, step):
        w = ic_s.iloc[i:i+window_size]
        windows.append(w.mean())
    if windows:
        wf_ic = pd.Series(windows)
        wf_results[name] = {
            'mean_ic': ic_s.mean(),
            'wf_mean': wf_ic.mean(),
            'wf_std': wf_ic.std(),
            'wf_min': wf_ic.min(),
            'wf_max': wf_ic.max(),
            'wf_positive_ratio': (wf_ic > 0).mean(),
            'stability': 1 - wf_ic.std() / max(abs(wf_ic.mean()), 0.001),
        }

wf_df = pd.DataFrame(wf_results).T
wf_df = wf_df.sort_values('wf_mean', ascending=False)
wf_df.to_csv(f'{out}/walk_forward_stability.csv')
print(f"{'Factor':15s} {'Mean IC':>7s} {'WF_mean':>7s} {'WF_std':>6s} {'WF_min':>6s} {'WF_max':>6s} {'pos%':>5s} {'Stability':>9s}")
print('-' * 65)
for name, row in wf_df.head(20).iterrows():
    print(f"{name:15s} {row['mean_ic']:7.4f} {row['wf_mean']:7.4f} {row['wf_std']:6.4f} {row['wf_min']:6.4f} {row['wf_max']:6.4f} {row['wf_positive_ratio']:4.0%} {row['stability']:9.2f}")

# Plot stability for top factors
fig, ax = plt.subplots(figsize=(14, 6))
top5 = wf_df.head(5).index
alpha = 0.7
for name in top5:
    ic_s = results[name].ic_analysis.rolling_ic
    if len(ic_s) < 120: continue
    roll = ic_s.rolling(60).mean().dropna()
    ax.plot(roll.index, roll.values, label=name, alpha=alpha)
ax.axhline(0, color='black', lw=0.5)
ax.set_title('Rolling 60d IC (Top 5 Factors)')
ax.set_ylabel('IC')
ax.legend()
fig.tight_layout()
fig.savefig(f'{out}/walk_forward_ic.png', dpi=150)
plt.close(fig)

# Composite walk-forward
print('\n' + '=' * 60)
print('COMPOSITE FACTOR WALK-FORWARD')
print('=' * 60)
for comp_name in ['ew_zscore', 'icir_zscore', 'top3_zscore']:
    if comp_name in wf_results:
        r = wf_results[comp_name]
        print(f"{comp_name:15s} mean_IC={r['mean_ic']:.4f}  WF_std={r['wf_std']:.4f}  stability={r['stability']:.2f}")

print(f'\nResults saved to {out}/')
