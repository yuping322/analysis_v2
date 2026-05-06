import pandas as pd, numpy as np, pickle, os, sys, logging, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('multi_period')

from analysis_v2.evaluation import QualityGate
from analysis_v2.evaluation.data import build_returns_panel

OUT = 'evaluation_results/advanced'
CACHE_PVT = f'{OUT}/_pivoted.pkl'

logger.info(f"Loading pivoted data from {CACHE_PVT}")
t0 = time.time()
c, o, h, l, v, a, rets, pe, mc = pickle.load(open(CACHE_PVT, 'rb'))
logger.info(f"Loaded {len(c)} days x {c.shape[1]} stocks ({time.time()-t0:.1f}s)")

covered = mc.apply(lambda s: s.dropna().shape[0], axis=1)
ref_date = covered[covered >= 800].index[-1] if (covered >= 800).any() else mc.index[-1]
logger.info(f"Reference date: {ref_date.date()} ({int(covered.loc[ref_date])} stocks)")
top = mc.loc[ref_date].dropna().sort_values(ascending=False).head(800).index
c = c[c.columns.intersection(top)]
o = o[o.columns.intersection(top)]; h = h[h.columns.intersection(top)]
l = l[l.columns.intersection(top)]; v = v[v.columns.intersection(top)]
a = a[a.columns.intersection(top)]
pe = pe[pe.columns.intersection(top)]; mc = mc[mc.columns.intersection(top)]
rets = rets[rets.columns.intersection(top)]
logger.info(f"Shape: {len(c)} days x {c.shape[1]} stocks")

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

SPLIT_DATE = '2024-01-01'
factors = build_factors(c, o, h, l, v, a, rets, pe, mc)
rp_1d = build_returns_panel(c, periods=[1])
qg = QualityGate({'min_periods': 10, 'groups': 5})

def _eval(name, fp, rp):
    if isinstance(fp, pd.Series): fp = fp.to_frame()
    fpc = fp.iloc[60:].dropna(axis=1, thresh=len(fp)//3)
    if fpc.shape[1] < 50 or len(fpc) < 20: return None
    try:
        return qg.validate_factor(fpc, {1: rp[1].reindex(index=fpc.index, columns=fpc.columns)}, factor_name=name)
    except Exception as e:
        logger.warning(f'{name}: {e}'); return None

train_res = {}
for name, fp in factors.items():
    tr = _eval(f'{name}_tr', fp.loc[fp.index < SPLIT_DATE], rp_1d)
    if tr is not None: train_res[name] = tr

def xz(df):
    return df.subtract(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0,np.nan), axis=0).fillna(0)

def _dir(n):
    return np.sign(train_res[n].ic_analysis.ic_mean)

sel = ['dvol_20', 'ma20_bias', 'mf_net', 'vol_20', 'vwap_rat']
logger.info(f"Using selected factors: {sel}")

def _z_align(n):
    fp = factors[n] if isinstance(factors[n], pd.DataFrame) else factors[n].to_frame()
    return xz(fp).reindex(index=c.index, columns=c.columns).fillna(0)

composites = {}

z = None
for n in sel:
    zs = _z_align(n) * _dir(n)
    z = zs if z is None else z.loc[z.index.intersection(zs.index), z.columns.intersection(zs.columns)] + zs.loc[z.index.intersection(z.index), z.columns.intersection(z.columns)]
composites['ew_zscore'] = z / len(sel)

top3 = sorted(sel, key=lambda n: abs(train_res[n].ic_analysis.ic_mean), reverse=True)[:3]
z = None
for n in top3:
    zs = _z_align(n) * _dir(n)
    z = zs if z is None else z.loc[z.index.intersection(zs.index), z.columns.intersection(zs.columns)] + zs.loc[z.index.intersection(z.index), z.columns.intersection(z.columns)]
composites['top3_zscore'] = z / len(top3)

ir_w = {n: abs(train_res[n].ic_analysis.ic_ir) for n in sel if not np.isnan(abs(train_res[n].ic_analysis.ic_ir)) and abs(train_res[n].ic_analysis.ic_ir) > 0}
if ir_w:
    t = sum(ir_w.values()); z = None
    for n, w in ir_w.items():
        zs = _z_align(n) * _dir(n) * w
        z = zs if z is None else z.loc[z.index.intersection(zs.index), z.columns.intersection(zs.columns)] + zs.loc[z.index.intersection(z.index), z.columns.intersection(z.columns)]
    composites['icir_zscore'] = z / t

PERIODS = [1, 5, 20]
logger.info(f"Building returns for periods {PERIODS}...")
rp_multi = build_returns_panel(c, periods=PERIODS)

qg_multi = QualityGate({'min_periods': 10, 'groups': 5})

results = []
for cn, cd in composites.items():
    fc = cd.iloc[10:].dropna(axis=1, thresh=len(cd)//3)
    if fc.shape[1] < 50 or len(fc) < 20:
        logger.warning(f"{cn}: too few stocks ({fc.shape[1]}) or dates ({len(fc)})")
        results.append({'Composite': cn, '1d IC': np.nan, '1d IR': np.nan,
                        '5d IC': np.nan, '5d IR': np.nan, '20d IC': np.nan, '20d IR': np.nan})
        continue
    ic_data = {}
    for p in PERIODS:
        try:
            rp_single = {p: rp_multi[p].reindex(index=fc.index, columns=fc.columns)}
            res = qg_multi.validate_factor(fc, rp_single, factor_name=f'{cn}_{p}d')
            ic_data[p] = (res.ic_analysis.ic_mean, res.ic_analysis.ic_ir)
        except Exception as e:
            logger.warning(f'{cn} {p}d: {e}')
            ic_data[p] = (np.nan, np.nan)
    results.append({
        'Composite': cn,
        '1d IC': ic_data[1][0], '1d IR': ic_data[1][1],
        '5d IC': ic_data[5][0], '5d IR': ic_data[5][1],
        '20d IC': ic_data[20][0], '20d IR': ic_data[20][1],
    })
    logger.info(f"{cn:15s}  1d IC={ic_data[1][0]:.4f} IR={ic_data[1][1]:.2f}  "
                f"5d IC={ic_data[5][0]:.4f} IR={ic_data[5][1]:.2f}  "
                f"20d IC={ic_data[20][0]:.4f} IR={ic_data[20][1]:.2f}")

print('\n' + '='*70)
print('COMPOSITE MULTI-PERIOD EVALUATION')
print('='*70)
header = f"{'Composite':20s} {'1d IC':>8s} {'1d IR':>8s} {'5d IC':>8s} {'5d IR':>8s} {'20d IC':>8s} {'20d IR':>8s}"
print(header)
print('-'*70)
for r in results:
    print(f"{r['Composite']:20s} {r['1d IC']:8.4f} {r['1d IR']:8.2f} {r['5d IC']:8.4f} {r['5d IR']:8.2f} {r['20d IC']:8.4f} {r['20d IR']:8.2f}")
print('='*70)

csv_path = f'{OUT}/multi_period.csv'
with open(csv_path, 'w') as f:
    f.write('Composite,1d IC,1d IR,5d IC,5d IR,20d IC,20d IR\n')
    for r in results:
        f.write(f"{r['Composite']},{r['1d IC']:.6f},{r['1d IR']:.6f},{r['5d IC']:.6f},{r['5d IR']:.6f},{r['20d IC']:.6f},{r['20d IR']:.6f}\n")
logger.info(f"Saved to {csv_path}")
logger.info("Done.")
