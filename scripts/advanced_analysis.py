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

# ── Train/Test split ──
SPLIT_DATE = '2024-01-01'
logger.info(f"Train: before {SPLIT_DATE} | Test: from {SPLIT_DATE}")

# ── Compute 13 diverse factors (full data for warm-up) ──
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
rp_full = build_returns_panel(c, periods=[1])
qg = QualityGate({'min_periods': 10, 'groups': 5})

def _eval(name, fp, rp):
    if isinstance(fp, pd.Series): fp = fp.to_frame()
    fpc = fp.iloc[60:].dropna(axis=1, thresh=len(fp)//3)
    if fpc.shape[1] < 50 or len(fpc) < 20: return None
    try:
        return qg.validate_factor(fpc, {1: rp[1].reindex(index=fpc.index, columns=fpc.columns)}, factor_name=name)
    except Exception as e:
        logger.warning(f'{name}: {e}'); return None

train_res, test_res = {}, {}
for name, fp in factors.items():
    tr = _eval(f'{name}_tr', fp.loc[fp.index < SPLIT_DATE], rp_full)
    if tr is not None: train_res[name] = tr
    te = _eval(f'{name}_te', fp.loc[fp.index >= SPLIT_DATE], rp_full)
    if te is not None: test_res[name] = te

names = sorted(train_res.keys())
logger.info(f"Train-period factors: {len(names)}")

# ── 1. Correlation matrix (train IC) ──
logger.info("Correlation matrix...")
ic_s = {n: train_res[n].ic_analysis.rolling_ic for n in names if hasattr(train_res[n], 'ic_analysis')}
cm = pd.DataFrame(ic_s).corr(method='spearman')
print('\n' + '='*60)
print('IC CORRELATION MATRIX (TRAIN)')
print('='*60)
print(cm.round(3).to_string())
print('\nREDUNDANT (|r|>0.7):')
for i, n1 in enumerate(names):
    if n1 not in cm.index: continue
    for n2 in names[i+1:]:
        if n2 not in cm.columns: continue
        rv = cm.loc[n1, n2]
        if abs(rv) > 0.7: print(f'  {n1:12s} ~ {n2:12s}  r={rv:.3f}')

# ── 2. Composite (train→test OOS) ──
logger.info("Multi-factor composite (train→test)...")
def xz(df):
    return df.subtract(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0,np.nan), axis=0).fillna(0)

def _dir(n):
    return np.sign(train_res[n].ic_analysis.ic_mean)

sel = []
for n in sorted(names):
    ic = train_res[n].ic_analysis.ic_mean
    if abs(ic) < IC_MIN: continue
    redundant = any(n in cm.index and s in cm.columns and abs(cm.loc[n, s]) > REDUNDANCY_CORR for s in sel)
    if not redundant: sel.append(n)
logger.info(f"Selected {len(sel)}: {sel}")

def _z_align(n):
    fp = factors[n] if isinstance(factors[n], pd.DataFrame) else factors[n].to_frame()
    return xz(fp).reindex(index=c.index, columns=c.columns).fillna(0)

composites = {}

# EW
z = None
for n in sel:
    zs = _z_align(n) * _dir(n)
    z = zs if z is None else z.loc[z.index.intersection(zs.index), z.columns.intersection(zs.columns)] + zs.loc[z.index.intersection(z.index), z.columns.intersection(z.columns)]
composites['ew_zscore'] = z / len(sel)

# Top3
top3 = sorted(sel, key=lambda n: abs(train_res[n].ic_analysis.ic_mean), reverse=True)[:3]
z = None
for n in top3:
    zs = _z_align(n) * _dir(n)
    z = zs if z is None else z.loc[z.index.intersection(zs.index), z.columns.intersection(zs.columns)] + zs.loc[z.index.intersection(z.index), z.columns.intersection(z.columns)]
composites['top3_zscore'] = z / len(top3)

# ICIR-weighted
ir_w = {n: abs(train_res[n].ic_analysis.ic_ir) for n in sel if not np.isnan(abs(train_res[n].ic_analysis.ic_ir)) and abs(train_res[n].ic_analysis.ic_ir) > 0}
if ir_w:
    t = sum(ir_w.values()); z = None
    for n, w in ir_w.items():
        zs = _z_align(n) * _dir(n) * w
        z = zs if z is None else z.loc[z.index.intersection(zs.index), z.columns.intersection(zs.columns)] + zs.loc[z.index.intersection(z.index), z.columns.intersection(z.columns)]
    composites['icir_zscore'] = z / t

# Evaluate composites on train + test
for cn, cd in composites.items():
    fc = cd.iloc[10:].dropna(axis=1, thresh=len(cd)//3)
    if fc.shape[1] < 50 or len(fc) < 20: continue
    tr = _eval(f'{cn}_tr', fc.loc[fc.index < SPLIT_DATE], rp_full)
    te = _eval(f'{cn}_te', fc.loc[fc.index >= SPLIT_DATE], rp_full)
    if tr: train_res[cn] = tr
    if te: test_res[cn] = te

# ── 3. Train vs Test comparison ──
print('\n' + '='*80)
print('TRAIN vs TEST IC COMPARISON')
print('='*80)
all_n = [n for n in names + list(composites.keys()) if n in train_res and n in test_res]
rows = []
for n in all_n:
    tr_ic = train_res[n].ic_analysis.ic_mean; te_ic = test_res[n].ic_analysis.ic_mean
    tr_ir = train_res[n].ic_analysis.ic_ir; te_ir = test_res[n].ic_analysis.ic_ir
    rows.append({'n': n, 'tr_ic': tr_ic, 'te_ic': te_ic, 'tr_ir': tr_ir, 'te_ir': te_ir})
comp = pd.DataFrame(rows).sort_values('te_ic', ascending=False)
print(f"{'Factor':16s} {'TrainIC':>8s} {'TestIC':>8s} {'TrainIR':>8s} {'TestIR':>8s}")
for _, r in comp.iterrows():
    print(f"{r['n']:16s} {r['tr_ic']:8.4f} {r['te_ic']:8.4f} {r['tr_ir']:8.2f} {r['te_ir']:8.2f}")

# ── 4. Walk-Forward (train only, single-factor only) ──
print('\n' + '='*60)
print('WALK-FORWARD MULTI-WINDOW (TRAIN)')
print('='*60)
wf = {}
for n in names:
    ic = train_res[n].ic_analysis.rolling_ic
    if len(ic) < max(WF_WINDOWS): continue
    stats = {'mean': ic.mean()}
    for win in WF_WINDOWS:
        w = [ic.iloc[i:i+win].mean() for i in range(0, len(ic)-win, WF_STEP)]
        if not w: continue
        s = pd.Series(w)
        stats.update({f'wf{win}_mean': s.mean(), f'wf{win}_std': s.std(), f'wf{win}_pos': (s>0).mean(), f'wf{win}_stab': 1 - s.std()/max(abs(s.mean()),0.001)})
    wf[n] = stats
wf_df = pd.DataFrame(wf).T
agg = pd.DataFrame(index=wf_df.index)
agg['mean'] = wf_df['mean']
for win in WF_WINDOWS:
    c = f'wf{win}_mean'
    if c in wf_df.columns: agg[f'm{win}'] = wf_df[c]
agg['wf_mean'] = agg[[c for c in agg.columns if c.startswith('m')]].mean(1)
agg['wf_stab'] = wf_df[[f'wf{w}_stab' for w in WF_WINDOWS if f'wf{w}_stab' in wf_df.columns]].mean(1)
agg['wf_pos'] = wf_df[[f'wf{w}_pos' for w in WF_WINDOWS if f'wf{w}_pos' in wf_df.columns]].mean(1)
agg = agg.sort_values('wf_mean', ascending=False)
agg.to_csv(f'{OUT}/walk_forward.csv')
print(f"{'Factor':15s} {'MeanIC':>7s} {'WF_IC':>7s} {'Stab':>7s} {'pos%':>5s}", end='')
for win in WF_WINDOWS: print(f" {'m'+str(win):>7s}", end='')
print()
for n, r in agg.head(20).iterrows():
    print(f"{n:15s} {r['mean']:7.4f} {r['wf_mean']:7.4f} {r['wf_stab']:7.2f} {r['wf_pos']:5.0%}", end='')
    for win in WF_WINDOWS:
        c = f'm{win}'
        if c in r: print(f" {r[c]:7.4f}", end='')
    print()

fig, ax = plt.subplots(figsize=(14, 6))
for n in agg.head(5).index:
    s = train_res[n].ic_analysis.rolling_ic.rolling(60).mean().dropna()
    ax.plot(s.index, s.values, label=n, alpha=0.7)
ax.axhline(0, color='black', lw=0.5)
ax.set_title('Rolling 60d IC - Train (Top 5)'); ax.set_ylabel('IC'); ax.legend()
fig.tight_layout(); fig.savefig(f'{OUT}/wf_ic.png', dpi=150); plt.close(fig)

print(f'\nResults in {OUT}/')
