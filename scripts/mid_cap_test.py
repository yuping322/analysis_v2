"""
Mid-cap composite factor pipeline (stocks ranked 800-1600 by market cap).
Mirrors advanced_analysis.py logic exactly, with a different market-cap slice.
"""
import pandas as pd, numpy as np, os, sys, logging, time, pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('midcap')
from analysis_v2.evaluation import QualityGate, FactorScorer, create_tear_sheet
from analysis_v2.evaluation.data import build_returns_panel

OUT = 'evaluation_results/advanced'
os.makedirs(OUT, exist_ok=True)

IC_MIN = 0.01
REDUNDANCY_CORR = 0.5
CACHE_PVT = f'{OUT}/_pivoted.pkl'

# ── 1. Load pivoted data ──
logger.info(f"Loading pivoted data from {CACHE_PVT}")
t0 = time.time()
c, o, h, l, v, a, rets, pe, mc = pickle.load(open(CACHE_PVT, 'rb'))
logger.info(f"Loaded {len(c)} days x {c.shape[1]} stocks ({time.time()-t0:.1f}s)")

# ── 2. Select mid-cap stocks: ranks 800-1600 (exclusive) ──
covered = mc.apply(lambda s: s.dropna().shape[0], axis=1)
ref_date = covered[covered >= 1600].index[-1] if (covered >= 1600).any() else mc.index[-1]
logger.info(f"Reference date for stock selection: {ref_date.date()} ({int(covered.loc[ref_date])} stocks)")
all_sorted = mc.loc[ref_date].dropna().sort_values(ascending=False)
mid = all_sorted.iloc[800:1600].index
logger.info(f"Mid-cap stocks selected: {len(mid)} (ranks 800-1600)")

c = c[c.columns.intersection(mid)]
o = o[o.columns.intersection(mid)]; h = h[h.columns.intersection(mid)]
l = l[l.columns.intersection(mid)]; v = v[v.columns.intersection(mid)]
a = a[a.columns.intersection(mid)]
pe = pe[pe.columns.intersection(mid)]; mc = mc[mc.columns.intersection(mid)]
rets = rets[rets.columns.intersection(mid)]
logger.info(f"Data: {len(c)} days x {c.shape[1]} stocks")

# ── Train/Test split ──
SPLIT_DATE = '2024-01-01'
logger.info(f"Train: before {SPLIT_DATE} | Test: from {SPLIT_DATE}")

# ── 3. Build 13 factors ──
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

# ── 4. Correlation matrix (train IC) ──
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

# ── 5. Composite (train -> test OOS) ──
logger.info("Multi-factor composite (train->test)...")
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

for cn, cd in composites.items():
    fc = cd.iloc[10:].dropna(axis=1, thresh=len(cd)//3)
    if fc.shape[1] < 50 or len(fc) < 20: continue
    tr = _eval(f'{cn}_tr', fc.loc[fc.index < SPLIT_DATE], rp_full)
    te = _eval(f'{cn}_te', fc.loc[fc.index >= SPLIT_DATE], rp_full)
    if tr: train_res[cn] = tr
    if te: test_res[cn] = te

# ── 6. Train vs Test comparison ──
print('\n' + '='*80)
print('TRAIN vs TEST IC COMPARISON (MID-CAP 800-1600)')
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

print(f'\nMid-cap results complete.')
