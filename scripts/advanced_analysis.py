"""
因子相关性矩阵 + 多因子复合 + Walk-Forward IC 稳定性
"""
import pandas as pd, numpy as np, glob, os, sys, logging, time, pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('adv')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis_v2.evaluation import QualityGate, FactorScorer, create_tear_sheet
from analysis_v2.evaluation.data import build_returns_panel

OUT = 'evaluation_results/advanced'
os.makedirs(OUT, exist_ok=True)

# ── Parameters ──
IC_MIN = 0.01           # 因子选择：最小 |IC|
REDUNDANCY_CORR = 0.5   # 因子选择：相关性冗余阈值
WF_WINDOWS = [40, 60, 80, 120]  # Walk-Forward 多窗口
WF_STEP = 20
CACHE_PVT = f'{OUT}/_pivoted.pkl'

if os.path.exists(CACHE_PVT):
    logger.info(f"Loading pivoted data from {CACHE_PVT}")
    t0 = time.time()
    c, o, h, l, v, a, rets, pe, mc = pickle.load(open(CACHE_PVT, 'rb'))
    logger.info(f"Loaded {len(c)} days x {c.shape[1]} stocks ({time.time()-t0:.1f}s)")
else:
    logger.info("Loading raw data..."); t0 = time.time()
    ad = []
    for p in sorted(glob.glob("data_cache/market_data/daily/stock_daily/date=*/data_0.parquet")):
        df = pd.read_parquet(p)
        if 'date' not in df.columns:
            df['date'] = pd.to_datetime(p.split('/')[-2].replace('date=', ''))
        else:
            df['date'] = pd.to_datetime(df['date'])
        ad.append(df)
    daily = pd.concat(ad, ignore_index=True).drop_duplicates(subset=['symbol','date'])
    c = daily.pivot_table(index='date', columns='symbol', values='close').astype(float)
    o = daily.pivot_table(index='date', columns='symbol', values='open').astype(float)
    h = daily.pivot_table(index='date', columns='symbol', values='high').astype(float)
    l = daily.pivot_table(index='date', columns='symbol', values='low').astype(float)
    v = daily.pivot_table(index='date', columns='symbol', values='volume').astype(float)
    a = daily.pivot_table(index='date', columns='symbol', values='amount').astype(float)
    rets = c.pct_change(fill_method=None).fillna(0)
    av = []
    for p in sorted(glob.glob("data_cache/market_data/daily/stock_valuation/date=*/data.parquet")):
        df = pd.read_parquet(p)
        if 'date' not in df.columns:
            df['date'] = pd.to_datetime(p.split('/')[-2].replace('date=', ''))
        else:
            df['date'] = pd.to_datetime(df['date'])
        av.append(df)
    val = pd.concat(av, ignore_index=True).drop_duplicates(subset=['symbol','date'])
    pe = val.pivot_table(index='date', columns='symbol', values='pe_ratio').astype(float)
    mc = val.pivot_table(index='date', columns='symbol', values='market_cap').astype(float)
    pickle.dump((c, o, h, l, v, a, rets, pe, mc), open(CACHE_PVT, 'wb'))
    logger.info(f"Data cached ({time.time()-t0:.1f}s)")

# limit to top 800 stocks using a well-covered recent date
covered = mc.apply(lambda s: s.dropna().shape[0], axis=1)
ref_date = covered[covered >= 800].index[-1] if (covered >= 800).any() else mc.index[-1]
logger.info(f"Reference date for stock selection: {ref_date.date()} ({int(covered.loc[ref_date])} stocks)")
top = mc.loc[ref_date].dropna().sort_values(ascending=False).head(800).index
c = c[c.columns.intersection(top)]
o = o[o.columns.intersection(top)]; h = h[h.columns.intersection(top)]
l = l[l.columns.intersection(top)]; v = v[v.columns.intersection(top)]
a = a[a.columns.intersection(top)]
pe = pe[pe.columns.intersection(top)]; mc = mc[mc.columns.intersection(top)]
rets = rets[rets.columns.intersection(top)]
logger.info(f"Data: {len(c)} days x {c.shape[1]} stocks")

# ── Compute 13 diverse factors ──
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

logger.info("Computing 13 factors...")
factors = build_factors(c, o, h, l, v, a, rets, pe, mc)
rp = build_returns_panel(c, periods=[1])
qg = QualityGate({'min_periods': 10, 'groups': 5})
results = {}
for name, fp in factors.items():
    if isinstance(fp, pd.Series): fp = fp.to_frame()
    fpc = fp.iloc[60:].dropna(axis=1, thresh=len(fp)//3)
    if fpc.shape[1] < 50: continue
    rpa = {1: rp[1].reindex(index=fpc.index, columns=fpc.columns)}
    try:
        results[name] = qg.validate_factor(fpc, rpa, factor_name=name)
    except Exception as e:
        logger.warning(f'{name}: {e}')

names = sorted(results.keys())

# ── 1. Correlation matrix ──
logger.info("Correlation matrix...")
ic_series = {n: results[n].ic_analysis.rolling_ic for n in names if hasattr(results[n], 'ic_analysis')}
cm = pd.DataFrame(ic_series).corr(method='spearman')
print('\n' + '='*60)
print('IC CORRELATION MATRIX')
print('='*60)
print(cm.round(3).to_string())
print('\nREDUNDANT (|r|>0.7):')
for i, n1 in enumerate(names):
    if n1 not in cm.index: continue
    for n2 in names[i+1:]:
        if n2 not in cm.columns: continue
        rv = cm.loc[n1, n2]
        if abs(rv) > 0.7:
            print(f'  {n1:12s} ~ {n2:12s}  r={rv:.3f}')

# ── 2. Composite ──
logger.info("Multi-factor composite...")
def xz(df):
    return df.subtract(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0,np.nan), axis=0).fillna(0)

def _dir(n):
    return np.sign(results[n].ic_analysis.ic_mean)

sel = []
for n in sorted(names):
    ic = results[n].ic_analysis.ic_mean
    if abs(ic) < IC_MIN: continue
    redundant = False
    for s in sel:
        if n in cm.index and s in cm.columns and abs(cm.loc[n, s]) > REDUNDANCY_CORR:
            redundant = True; break
    if not redundant:
        sel.append(n)
logger.info(f"Selected {len(sel)}: {sel}")

z_sum = None
for n in sel:
    fp = factors[n] if isinstance(factors[n], pd.DataFrame) else factors[n].to_frame()
    z = xz(fp).reindex(index=c.index, columns=c.columns).fillna(0) * _dir(n)
    z_sum = z.copy() if z_sum is None else z_sum.loc[z.index.intersection(z_sum.index), z.columns.intersection(z_sum.columns)] + z.loc[z.index.intersection(z_sum.index), z.columns.intersection(z_sum.columns)]
composites = {}
composites['ew_zscore'] = z_sum / len(sel)

top3 = sorted(sel, key=lambda n: abs(results[n].ic_analysis.ic_mean), reverse=True)[:3]
logger.info(f"Top3: {top3}")
z3 = None
for n in top3:
    fp = factors[n] if isinstance(factors[n], pd.DataFrame) else factors[n].to_frame()
    z = xz(fp).reindex(index=c.index, columns=c.columns).fillna(0) * _dir(n)
    z3 = z.copy() if z3 is None else z3.loc[z.index.intersection(z3.index), z.columns.intersection(z3.columns)] + z.loc[z.index.intersection(z3.index), z.columns.intersection(z3.columns)]
composites['top3_zscore'] = z3 / len(top3)

ir_w = {}
for n in sel:
    ir = abs(results[n].ic_analysis.ic_ir)
    if not np.isnan(ir) and ir > 0: ir_w[n] = ir
total = sum(ir_w.values())
if total > 0:
    zw = None
    for n, w in ir_w.items():
        fp = factors[n] if isinstance(factors[n], pd.DataFrame) else factors[n].to_frame()
        z = (xz(fp).reindex(index=c.index, columns=c.columns).fillna(0) * _dir(n)) * w
        zw = z.copy() if zw is None else zw.loc[z.index.intersection(zw.index), z.columns.intersection(zw.columns)] + z.loc[z.index.intersection(zw.index), z.columns.intersection(zw.columns)]
    composites['icir_zscore'] = zw / total

rp = build_returns_panel(c, periods=[1])
qg = QualityGate({'min_periods': 10, 'groups': 5})
for cn, cd in composites.items():
    fc = cd.iloc[10:].dropna(axis=1, thresh=len(cd)//3)
    if fc.shape[1] < 50 or len(fc) < 20: continue
    try:
        results[cn] = qg.validate_factor(fc, {1: rp[1].reindex(index=fc.index, columns=fc.columns)}, factor_name=cn)
    except Exception as e:
        logger.warning(f'{cn}: {e}')

# ── 3. Final ranking ──
print('\n' + '='*60)
print('FINAL RANKING')
print('='*60)
all_n = [n for n in list(composites.keys()) + names if n in results]
scores = FactorScorer().score_batch({k: results[k] for k in all_n})
cols = ['factor_name','total_score','grade','ic','ir','spread','stability','capacity']
print(scores[[c for c in cols if c in scores.columns]].to_string())

# ── 4. Walk-Forward ──
print('\n' + '='*60)
print('WALK-FORWARD MULTI-WINDOW IC')
print('='*60)
wf = {}
for n in all_n:
    ic = results[n].ic_analysis.rolling_ic
    if len(ic) < max(WF_WINDOWS): continue
    stats = {'mean': ic.mean()}
    for win in WF_WINDOWS:
        w = [ic.iloc[i:i+win].mean() for i in range(0, len(ic)-win, WF_STEP)]
        if not w: continue
        s = pd.Series(w)
        stats.update({
            f'wf{win}_mean': s.mean(),
            f'wf{win}_std': s.std(),
            f'wf{win}_pos': (s>0).mean(),
            f'wf{win}_stab': 1 - s.std() / max(abs(s.mean()), 0.001),
        })
    wf[n] = stats

wf_df = pd.DataFrame(wf).T
agg = pd.DataFrame(index=wf_df.index)
agg['mean'] = wf_df['mean']
for win in WF_WINDOWS:
    col = f'wf{win}_mean'
    if col in wf_df.columns:
        agg[f'm{win}'] = wf_df[col]
agg['wf_mean'] = agg[[c for c in agg.columns if c.startswith('m')]].mean(axis=1)
agg['wf_stab'] = wf_df[[f'wf{w}_stab' for w in WF_WINDOWS if f'wf{w}_stab' in wf_df.columns]].mean(axis=1)
agg['wf_pos'] = wf_df[[f'wf{w}_pos' for w in WF_WINDOWS if f'wf{w}_pos' in wf_df.columns]].mean(axis=1)
agg = agg.sort_values('wf_mean', ascending=False)
agg.to_csv(f'{OUT}/walk_forward.csv')

print(f"{'Factor':15s} {'Mean':>7s} {'WMean':>7s} {'Stab':>7s} {'pos%':>5s}", end='')
for win in WF_WINDOWS:
    print(f" {'m'+str(win):>7s}", end='')
print()
for n, r in agg.head(20).iterrows():
    print(f"{n:15s} {r['mean']:7.4f} {r['wf_mean']:7.4f} {r['wf_stab']:7.2f} {r['wf_pos']:5.0%}", end='')
    for win in WF_WINDOWS:
        col = f'm{win}'
        print(f" {r.get(col,0):7.4f}", end='') if col in r else None
    print()

fig, ax = plt.subplots(figsize=(14, 6))
for n in agg.head(5).index:
    s = results[n].ic_analysis.rolling_ic.rolling(60).mean().dropna()
    ax.plot(s.index, s.values, label=n, alpha=0.7)
ax.axhline(0, color='black', lw=0.5)
ax.set_title('Rolling 60d IC (Top 5)'); ax.set_ylabel('IC'); ax.legend()
fig.tight_layout(); fig.savefig(f'{OUT}/wf_ic.png', dpi=150); plt.close(fig)

print(f'\nResults in {OUT}/')
