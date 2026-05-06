"""
Rolling Walk-Forward Validation for 3 Composite Factors (EW, ICIR, Top3)
"""
import pandas as pd, numpy as np, os, sys, pickle, time, logging, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('wf')
from analysis_v2.evaluation.data import build_returns_panel
from analysis_v2.evaluation.ic_core import cross_sectional_ic

OUT = 'evaluation_results/advanced'
CACHE_PVT = f'{OUT}/_pivoted.pkl'

# ── Load ──
t0 = time.time()
with open(CACHE_PVT, 'rb') as f:
    c, o, h, l, v, a, rets, pe, mc = pickle.load(f)
logger.info(f"Loaded {c.shape[0]} days x {c.shape[1]} stocks ({time.time()-t0:.1f}s)")

# ── Top 800 ──
covered = mc.apply(lambda s: s.dropna().shape[0], axis=1)
ref_date = covered[covered >= 800].index[-1] if (covered >= 800).any() else mc.index[-1]
top = mc.loc[ref_date].dropna().sort_values(ascending=False).head(800).index
c = c[c.columns.intersection(top)]
o = o[o.columns.intersection(top)]; h = h[h.columns.intersection(top)]
l = l[l.columns.intersection(top)]; v = v[v.columns.intersection(top)]
a = a[a.columns.intersection(top)]
pe = pe[pe.columns.intersection(top)]; mc = mc[mc.columns.intersection(top)]
rets = rets[rets.columns.intersection(top)]
logger.info(f"Top 800: {c.shape[0]} days x {c.shape[1]} stocks")

# ── Build 13 factors (full period) ──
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

logger.info("Computing 13 factors for full period...")
factors = build_factors(c, o, h, l, v, a, rets, pe, mc)
rp1 = build_returns_panel(c, periods=[1])[1]

def xz(df):
    return df.subtract(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0,np.nan), axis=0).fillna(0)

# Precompute cross-sectional z-scores for all factors
z_factors = {}
for name, fp in factors.items():
    fp_df = fp if isinstance(fp, pd.DataFrame) else fp.to_frame()
    z_factors[name] = xz(fp_df).reindex(index=c.index, columns=c.columns).fillna(0)

# ── Rolling windows ──
windows = []
for i in range(30):
    train_start = pd.Timestamp('2017-01-01') + pd.DateOffset(months=i*6)
    train_end = train_start + pd.DateOffset(years=3) - pd.DateOffset(days=1)
    test_start = train_end + pd.DateOffset(days=1)
    test_end = test_start + pd.DateOffset(months=6) - pd.DateOffset(days=1)
    if test_start > c.index[-1]:
        break
    if test_end > c.index[-1]:
        test_end = c.index[-1]
    windows.append((train_start, train_end, test_start, test_end))

logger.info(f"Generated {len(windows)} rolling windows")

def compute_ic(comp, start, end, rp):
    idx = comp.index[(comp.index >= start) & (comp.index <= end)]
    if len(idx) < 5:
        return np.nan
    c_sub = comp.loc[idx]
    r_sub = rp.reindex(index=c_sub.index, columns=c_sub.columns)
    ic_s = cross_sectional_ic(c_sub, r_sub).dropna()
    return ic_s.mean() if len(ic_s) > 0 else np.nan

# ── Run windows ──
rows = []
for i, (ts, te, tts, tte) in enumerate(windows):
    logger.info(f"=== Window {i+1}: Train {ts.date()}~{te.date()} → Test {tts.date()}~{tte.date()} ===")
    w0 = time.time()

    # 1. Compute train IC for each factor
    train_ic = {}
    train_ic_series = {}
    for name in factors:
        fp = factors[name]
        idx = fp.index[(fp.index >= ts) & (fp.index <= te)]
        if len(idx) < 20:
            continue
        f_train = fp.loc[idx]
        r_train = rp1.reindex(index=f_train.index, columns=f_train.columns)
        ic_s = cross_sectional_ic(f_train, r_train).dropna()
        if len(ic_s) > 0:
            train_ic[name] = ic_s.mean()
            train_ic_series[name] = ic_s

    # 2. Select |IC| > 0.01
    sel = sorted([n for n in factors if n in train_ic and abs(train_ic[n]) > 0.01])

    # 3. Remove redundant (|r| > 0.5)
    if len(sel) >= 2:
        ic_df = pd.DataFrame({n: train_ic_series[n] for n in sel})
        corr = ic_df.corr(method='spearman')
        keep = []
        for n in sorted(sel, key=lambda n: abs(train_ic[n]), reverse=True):
            if not any(abs(corr.loc[n, s]) > 0.5 for s in keep):
                keep.append(n)
        sel = keep
    n_sel = len(sel)
    logger.info(f"  Selected {n_sel} factors: {sel}  ({time.time()-w0:.1f}s)")

    if n_sel == 0:
        rows.append({'window': f"W{i+1}", 'train': f"{ts.date()}~{te.date()}", 'test': f"{tts.date()}~{tte.date()}",
                     'n_factors': 0, 'ew_zscore_train_ic': np.nan, 'ew_zscore_test_ic': np.nan,
                     'icir_zscore_train_ic': np.nan, 'icir_zscore_test_ic': np.nan,
                     'top3_zscore_train_ic': np.nan, 'top3_zscore_test_ic': np.nan})
        continue

    def _dir(n):
        return np.sign(train_ic[n])

    # 4. Build composites
    def _build_composite(names, weights=None):
        z = None
        for n in names:
            zs = z_factors[n] * _dir(n)
            if weights is not None:
                zs = zs * weights[n]
            if z is None:
                z = zs.copy()
            else:
                ci = z.index.intersection(zs.index)
                cc = z.columns.intersection(zs.columns)
                z = z.loc[ci, cc] + zs.loc[ci, cc]
        if weights is not None:
            z = z / sum(weights.values())
        else:
            z = z / len(names)
        return z

    # EW
    comp_ew = _build_composite(sel)

    # Top3
    top3n = sorted(sel, key=lambda n: abs(train_ic[n]), reverse=True)[:3]
    comp_top3 = _build_composite(top3n)

    # ICIR-weighted
    ir_w = {}
    for n in sel:
        ic_s = train_ic_series[n]
        ic_stdev = ic_s.std()
        if ic_stdev > 0:
            ir = abs(train_ic[n]) / ic_stdev
            if ir > 0:
                ir_w[n] = ir
    comp_icir = _build_composite(list(ir_w.keys()), ir_w) if ir_w else None

    # 5. Evaluate composites
    ic_ew_tr = compute_ic(comp_ew, ts, te, rp1)
    ic_ew_te = compute_ic(comp_ew, tts, tte, rp1)
    ic_top3_tr = compute_ic(comp_top3, ts, te, rp1)
    ic_top3_te = compute_ic(comp_top3, tts, tte, rp1)
    ic_ir_tr = compute_ic(comp_icir, ts, te, rp1) if comp_icir is not None else np.nan
    ic_ir_te = compute_ic(comp_icir, tts, tte, rp1) if comp_icir is not None else np.nan

    rows.append({
        'window': f"W{i+1}",
        'train': f"{ts.date()}~{te.date()}",
        'test': f"{tts.date()}~{tte.date()}",
        'n_factors': n_sel,
        'ew_zscore_train_ic': ic_ew_tr,
        'ew_zscore_test_ic': ic_ew_te,
        'icir_zscore_train_ic': ic_ir_tr,
        'icir_zscore_test_ic': ic_ir_te,
        'top3_zscore_train_ic': ic_top3_tr,
        'top3_zscore_test_ic': ic_top3_te,
    })
    logger.info(f"  Done: EW tr={ic_ew_tr:.4f} te={ic_ew_te:.4f} | ICIR tr={ic_ir_tr:.4f} te={ic_ir_te:.4f} | Top3 tr={ic_top3_tr:.4f} te={ic_top3_te:.4f}  ({time.time()-w0:.1f}s)")

# ── Print table ──
print('\n' + '='*130)
header = f"{'Window':8s} {'Train':24s} {'Test':24s} {'n':4s} {'ew_tr_ic':>8s} {'ew_te_ic':>8s} {'icir_tr_ic':>9s} {'icir_te_ic':>9s} {'top3_tr_ic':>9s} {'top3_te_ic':>9s}"
print(header)
print('='*130)
for r in rows:
    print(f"{r['window']:8s} {r['train']:24s} {r['test']:24s} {int(r['n_factors']):4d} {r['ew_zscore_train_ic']:8.4f} {r['ew_zscore_test_ic']:8.4f} {r['icir_zscore_train_ic']:9.4f} {r['icir_zscore_test_ic']:9.4f} {r['top3_zscore_train_ic']:9.4f} {r['top3_zscore_test_ic']:9.4f}")
print()

# ── Save ──
df = pd.DataFrame(rows)
df.to_csv(f'{OUT}/rolling_wf.csv', index=False)
logger.info(f"Results saved to {OUT}/rolling_wf.csv ({len(rows)} windows)")
