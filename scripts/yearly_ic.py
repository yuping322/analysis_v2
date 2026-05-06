"""
Yearly IC analysis: Spearman correlation of each factor vs next-day forward return,
broken down by test year (2024, 2025, 2026) and full test period.
"""
import pandas as pd, numpy as np, os, sys, pickle, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis_v2.evaluation.data import build_returns_panel
from scipy.stats import spearmanr

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=RuntimeWarning)

OUT = 'evaluation_results/advanced'
CACHE_PVT = f'{OUT}/_pivoted.pkl'

print("Loading pivoted data...")
c, o, h, l, v, a, rets, pe, mc = pickle.load(open(CACHE_PVT, 'rb'))
print(f"Loaded {len(c)} days x {c.shape[1]} stocks")

covered = mc.apply(lambda s: s.dropna().shape[0], axis=1)
ref_date = covered[covered >= 800].index[-1] if (covered >= 800).any() else mc.index[-1]
print(f"Reference date: {ref_date.date()} ({int(covered.loc[ref_date])} stocks)")
top = mc.loc[ref_date].dropna().sort_values(ascending=False).head(800).index
c = c[c.columns.intersection(top)]
o = o[o.columns.intersection(top)]; h = h[h.columns.intersection(top)]
l = l[l.columns.intersection(top)]; v = v[v.columns.intersection(top)]
a = a[a.columns.intersection(top)]
pe = pe[pe.columns.intersection(top)]; mc = mc[mc.columns.intersection(top)]
rets = rets[rets.columns.intersection(top)]
print(f"Data: {len(c)} days x {c.shape[1]} stocks")

def build_factors(c, o, h, l, v, a, rets, pe, mc):
    return {
        'size': np.log(mc).fillna(0),
        'vwap_rat': (c / (a / v.replace(0,np.nan)).replace(0,np.nan) - 1).fillna(0),
        'ma20_bias': (c / c.rolling(20).mean() - 1).fillna(0),
        'vol_20': rets.rolling(20, min_periods=10).std().fillna(0),
        'skew_60': rets.rolling(60, min_periods=20).skew().fillna(0),
        'kurt_60': rets.rolling(60, min_periods=20).kurt().fillna(0),
        'dvol_20': (a / a.rolling(20,min_periods=10).mean()).fillna(0),
        'vma_20': (v / v.rolling(20,min_periods=10).mean()).fillna(0),
        'mom_20': c.pct_change(20, fill_method=None).fillna(0),
        'rsi_14': (100 - 100 / (1 + rets.where(rets>0,0).rolling(14).mean() / (-rets.where(rets<0,0)).rolling(14).mean().replace(0,np.nan))).fillna(50),
        'body': (abs(c-o) / (h-l).replace(0,np.nan)).fillna(0),
        'ep': (1.0 / pe.replace([np.inf,-np.inf,0],np.nan)).fillna(0),
        'mf_net': (-rets * v).fillna(0),
    }

factors = build_factors(c, o, h, l, v, a, rets, pe, mc)
print(f"Computed {len(factors)} factors")

rp = build_returns_panel(c, periods=[1])
forward_ret = rp[1]

test_start = '2024-01-01'
test_ret = forward_ret.loc[forward_ret.index >= test_start]

def compute_mean_ic(factor_panel, returns_panel, min_stocks=10):
    common_dates = factor_panel.index.intersection(returns_panel.index)
    common_cols = factor_panel.columns.intersection(returns_panel.columns)
    fp = factor_panel.loc[common_dates, common_cols]
    rp = returns_panel.loc[common_dates, common_cols]
    ics = []
    for date in common_dates:
        fv = fp.loc[date].dropna()
        rv = rp.loc[date].reindex(fv.index).dropna()
        idx = fv.index.intersection(rv.index)
        if len(idx) > min_stocks:
            ics.append(spearmanr(fv[idx], rv[idx])[0])
    return np.nanmean(ics) if ics else np.nan

years = [2024, 2025, 2026]
factor_names = sorted(factors.keys())

print(f"\n{'Factor':>15s}  {'2024 IC':>8s}  {'2025 IC':>8s}  {'2026 IC':>8s}  {'Full IC':>8s}")
print('-' * 65)

for name in factor_names:
    fp = factors[name]
    if isinstance(fp, pd.Series):
        fp = fp.to_frame()
    test_fp = fp.loc[fp.index >= test_start]

    vals = {}
    for y in years:
        yr_fp = test_fp.loc[test_fp.index.year == y]
        yr_r = test_ret.loc[test_ret.index.year == y]
        vals[y] = compute_mean_ic(yr_fp, yr_r) if len(yr_fp) > 0 and len(yr_r) > 0 else np.nan

    vals['full'] = compute_mean_ic(test_fp, test_ret)
    print(f"{name:>15s}  {vals[2024]:8.4f}  {vals[2025]:8.4f}  {vals[2026]:8.4f}  {vals['full']:8.4f}")
