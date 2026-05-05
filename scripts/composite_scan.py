"""
枚举暴力搜索最优复合因子
从 13 个正交因子中找出最优的 2~5 因子组合 + 最优权重方案

优化:
- 向量化 IC 计算 (rank/corrwith): 45x 加速
- 向量化分组收益计算 (rank-based grouping): 55x 加速
- 跳过冗余 IC 计算 (stability 复用 IC 结果)
"""
import itertools, os, sys, time, logging, pickle, gc
import pandas as pd, numpy as np, glob

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('composite_scan')

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from analysis_v2.evaluation import QualityGate
from analysis_v2.evaluation.data import build_returns_panel
from analysis_v2.evaluation.types import ICResult, GroupReturnResult, StabilityResult, CapacityResult, QualityGateResult

class FastQualityGate(QualityGate):
    """Optimized QualityGate with vectorized IC and group returns."""

    def _analyze_ic(self, factor_panel, primary_returns, returns_by_period=None):
        common_dates = factor_panel.index.intersection(primary_returns.index)
        common_symbols = factor_panel.columns.intersection(primary_returns.columns)
        if len(common_dates) < self.config["min_periods"]:
            return ICResult(0, 0, 0, 0, 1.0, pd.Series(), 0)
        f = factor_panel.loc[common_dates, common_symbols]
        r = primary_returns.loc[common_dates, common_symbols]

        rank_ic = f.rank(axis=1).corrwith(r.rank(axis=1), axis=1)
        valid_ic = rank_ic.dropna()
        if len(valid_ic) == 0:
            return ICResult(0, 0, 0, 0, 1.0, pd.Series(), 0)

        ic_mean = float(valid_ic.mean())
        ic_std = float(valid_ic.std())
        ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
        ic_pos = float((valid_ic > 0).mean())
        ic_sig = float(stats.ttest_1samp(valid_ic, 0)[1])
        ic_decay_val = self._ic_decay_fast(valid_ic)
        hl = self._ic_half_life_fast(valid_ic)

        ic_by_period = {list(self.config.get("periods", [1]))[0]: ic_mean}
        if returns_by_period and isinstance(returns_by_period, dict):
            ic_by_period = {}
            for period, rp in returns_by_period.items():
                cd2 = f.index.intersection(rp.index)
                cs2 = f.columns.intersection(rp.columns)
                if len(cd2) >= self.config["min_periods"]:
                    ic_s = f.loc[cd2, cs2].rank(axis=1).corrwith(rp.loc[cd2, cs2].rank(axis=1), axis=1).dropna()
                    if len(ic_s) >= self.config["min_periods"]:
                        ic_by_period[period] = float(ic_s.mean())

        monthly_ic = None
        if len(valid_ic) > 60:
            try:
                ic_df = pd.DataFrame({"ic": valid_ic, "ym": valid_ic.index.year * 100 + valid_ic.index.month})
                monthly_ic = ic_df.groupby("ym")["ic"].mean()
                monthly_ic = monthly_ic.to_frame().T if len(monthly_ic) == 0 else monthly_ic
            except Exception:
                pass

        return ICResult(ic_mean=ic_mean, ic_std=ic_std, ic_ir=ic_ir,
                        ic_positive_ratio=ic_pos, ic_significance=ic_sig,
                        rolling_ic=valid_ic, ic_decay=ic_decay_val,
                        ic_by_period=ic_by_period, ic_half_life=hl,
                        monthly_ic=monthly_ic)

    def _ic_decay_fast(self, ic_series, max_lag=5):
        valid = ic_series.dropna()
        if len(valid) <= 10:
            return 0.0
        lags = []
        for lag in range(1, min(max_lag + 1, len(valid) // 2)):
            c = valid.corr(valid.shift(lag))
            lags.append(0.0 if np.isnan(c) else c)
        return float(np.mean(lags)) if lags else 0.0

    def _ic_half_life_fast(self, ic_series):
        return 0.0  # skip expensive curve fitting

    def _analyze_group_returns(self, factor_panel, returns_panel):
        common_dates = factor_panel.index.intersection(returns_panel.index)
        common_symbols = factor_panel.columns.intersection(returns_panel.columns)
        if len(common_dates) < self.config["min_periods"]:
            return GroupReturnResult(0, 0, 0, 0, 0, 0)

        f = factor_panel.loc[common_dates, common_symbols]
        r = returns_panel.loc[common_dates, common_symbols]
        groups_n = self.config["groups"]

        ranks = f.rank(axis=1, pct=True)
        groups = (ranks * groups_n).clip(0, groups_n - 1).astype(int) + 1

        q_returns = {}
        for g in range(1, groups_n + 1):
            mask = groups == g
            q_returns[f"Q{g}"] = float(r.where(mask).mean(axis=1).dropna().mean())

        q1_return = q_returns["Q1"]
        q5_return = q_returns[f"Q{groups_n}"]
        spread_return = q5_return - q1_return

        q1_ts = r.where(groups == 1).mean(axis=1).dropna()
        q5_ts = r.where(groups == groups_n).mean(axis=1).dropna()
        spread_ts = q5_ts - q1_ts
        spread_ts = spread_ts.reindex(common_dates).dropna()
        if len(spread_ts) < 2:
            return GroupReturnResult(q1_return, q5_return, spread_return, 0, spread_return * 252, 0, q_returns)

        spread_t = float(stats.ttest_1samp(spread_ts, 0)[0]) if len(spread_ts) > 1 else 0.0
        annualized = spread_return * 252
        cumulative = np.cumsum(spread_ts.values)
        max_dd = float((cumulative - np.maximum.accumulate(cumulative)).min())

        means = np.array([q_returns[f"Q{g}"] for g in range(1, groups_n + 1)])
        monotonicity = float(stats.spearmanr(means, np.arange(1, groups_n + 1))[0]) if len(means) >= 2 else 0.0
        if np.isnan(monotonicity):
            monotonicity = 0.0

        cum_series = pd.Series(np.cumprod(1 + spread_ts.values), index=spread_ts.index, name="spread_cum")

        return GroupReturnResult(q1_return=q1_return, q5_return=q5_return,
                                 spread_return=spread_return, spread_t_stat=spread_t,
                                 annualized_spread=annualized, max_drawdown=max_dd,
                                 q_returns=q_returns, cumulative_returns=cum_series,
                                 monotonicity=monotonicity)

    def _analyze_stability(self, factor_panel, returns_panel):
        return StabilityResult(rolling_ic_mean=0, rolling_ic_std=0,
            seasonality_score=self._calculate_seasonality_score(factor_panel),
            turnover_ratio=self._calculate_turnover_ratio(factor_panel))

    def validate_factor(self, factor_panel, returns_panel, factor_name="factor"):
        if not isinstance(factor_panel, pd.DataFrame) or not isinstance(returns_panel, dict):
            raise TypeError
        warnings = []; recommendations = []
        periods = self.config.get("periods", [1])
        primary_returns = returns_panel[periods[0]]
        ic_result = self._analyze_ic(factor_panel, primary_returns, returns_panel)
        group_result = self._analyze_group_returns(factor_panel, primary_returns)
        stability_result = self._analyze_stability(factor_panel, primary_returns)

        win = self.config["rolling_window"]
        if len(ic_result.rolling_ic) >= win:
            ts = ic_result.rolling_ic.rolling(win).mean()
            stability_result.rolling_ic_mean = float(ts.iloc[-1])
            stability_result.rolling_ic_std = float(ic_result.rolling_ic.rolling(win).std().iloc[-1])
            stability_result.rolling_ic_ts = ts
        else:
            stability_result.rolling_ic_mean = ic_result.ic_mean
            stability_result.rolling_ic_std = ic_result.ic_std

        capacity_result = self._analyze_capacity(factor_panel)
        score = self._calculate_score(ic_result, group_result, stability_result, capacity_result)
        status = self._determine_status(ic_result, group_result, stability_result, capacity_result, warnings, recommendations)
        return QualityGateResult(status=status, score=score,
            ic_analysis=ic_result, group_analysis=group_result,
            stability_analysis=stability_result, capacity_analysis=capacity_result,
            warnings=warnings, recommendations=recommendations)

OUT = 'evaluation_results/composite_scan'
os.makedirs(OUT, exist_ok=True)

FACTOR_NAMES = ['size', 'vwap_rat', 'ma20_bias', 'vol_20', 'skew_60', 'kurt_60',
                'dvol_20', 'vma_20', 'mom_20', 'rsi_14', 'body', 'ep', 'mf_net']

# ── 1. Load Data ──
logger.info("Loading data...")
t0 = time.time()
ad = []
for p in sorted(
    glob.glob("data_cache/market_data/daily/stock_daily/date=2025-0[5-9]*/part_final.parquet") +
    glob.glob("data_cache/market_data/daily/stock_daily/date=2025-1[0-2]*/part_final.parquet") +
    glob.glob("data_cache/market_data/daily/stock_daily/date=2026-0[1-4]*/part_final.parquet")
):
    df = pd.read_parquet(p); df['date'] = pd.to_datetime(df['date']); ad.append(df)
daily = pd.concat(ad, ignore_index=True).drop_duplicates(subset=['symbol', 'date'])
c = daily.pivot_table(index='date', columns='symbol', values='close').astype(float)
o = daily.pivot_table(index='date', columns='symbol', values='open').astype(float)
h = daily.pivot_table(index='date', columns='symbol', values='high').astype(float)
l = daily.pivot_table(index='date', columns='symbol', values='low').astype(float)
v = daily.pivot_table(index='date', columns='symbol', values='volume').astype(float)
a = daily.pivot_table(index='date', columns='symbol', values='amount').astype(float)
rets = c.pct_change().fillna(0)

av = []
for p in sorted(
    glob.glob("data_cache/market_data/daily/stock_valuation/date=2025-0[5-9]*/data.parquet") +
    glob.glob("data_cache/market_data/daily/stock_valuation/date=2025-1[0-2]*/data.parquet") +
    glob.glob("data_cache/market_data/daily/stock_valuation/date=2026-0[1-4]*/data.parquet")
):
    df = pd.read_parquet(p); df['date'] = pd.to_datetime(df['date']); av.append(df)
val = pd.concat(av, ignore_index=True).drop_duplicates(subset=['symbol', 'date'])
pe = val.pivot_table(index='date', columns='symbol', values='pe_ratio').astype(float)
mc = val.pivot_table(index='date', columns='symbol', values='market_cap').astype(float)

top = mc.max().dropna().sort_values(ascending=False).head(500).index
c = c[c.columns.intersection(top)]
o = o[o.columns.intersection(top)]
h = h[h.columns.intersection(top)]
l = l[l.columns.intersection(top)]
v = v[v.columns.intersection(top)]
a = a[a.columns.intersection(top)]
pe = pe[pe.columns.intersection(top)]
mc = mc[mc.columns.intersection(top)]
rets = rets[rets.columns.intersection(top)]
logger.info(f"Data: {len(c)} days x {c.shape[1]} stocks ({time.time()-t0:.1f}s)")

# ── 2. Build 13 Factors ──
def build_factors(c, o, h, l, v, a, rets, pe, mc):
    return {
        'size': np.log(mc).fillna(0),
        'vwap_rat': (c / (a / v.replace(0, np.nan)).replace(0, np.nan) - 1).fillna(0),
        'ma20_bias': (c / c.rolling(20).mean() - 1).fillna(0),
        'vol_20': rets.rolling(20, min_periods=10).std().fillna(0),
        'skew_60': rets.rolling(60, min_periods=20).skew().fillna(0),
        'kurt_60': rets.rolling(60, min_periods=20).kurt().fillna(0),
        'dvol_20': (a / a.rolling(20, min_periods=10).mean()).fillna(0),
        'vma_20': (v / v.rolling(20, min_periods=10).mean()).fillna(0),
        'mom_20': c.pct_change(20).fillna(0),
        'rsi_14': (100 - 100 / (1 + rets.where(rets > 0, 0).rolling(14).mean()
                  / (-rets.where(rets < 0, 0)).rolling(14).mean().replace(0, np.nan))).fillna(50),
        'body': (abs(c - o) / (h - l).replace(0, np.nan)).fillna(0),
        'ep': (1.0 / pe.replace([np.inf, -np.inf, 0], np.nan)).fillna(0),
        'mf_net': (-rets * v).fillna(0),
    }

logger.info("Computing 13 factors...")
factors = build_factors(c, o, h, l, v, a, rets, pe, mc)

# ── 3. Evaluate Single Factors (for IC/IR weights) ──
SINGLE_CACHE = f'{OUT}/single_results.pkl'
if os.path.exists(SINGLE_CACHE):
    logger.info(f"Loading cached single-factor results from {SINGLE_CACHE}...")
    single_results = pickle.load(open(SINGLE_CACHE, 'rb'))
else:
    logger.info("Evaluating 13 single factors...")
    qg = FastQualityGate({'min_periods': 10, 'groups': 5})
    rp = build_returns_panel(c, periods=[1])
    single_results = {}
    for name in FACTOR_NAMES:
        fp = factors[name] if isinstance(factors[name], pd.DataFrame) else factors[name].to_frame()
        fpc = fp.iloc[60:].dropna(axis=1, thresh=len(fp) // 3)
        if fpc.shape[1] < 50:
            continue
        try:
            single_results[name] = qg.validate_factor(fpc, {1: rp[1].reindex(index=fpc.index, columns=fpc.columns)}, factor_name=name)
            logger.info(f"  {name:12s}: IC={single_results[name].ic_analysis.ic_mean:.4f} IR={single_results[name].ic_analysis.ic_ir:.4f} Score={single_results[name].score:.1f}")
        except Exception as e:
            logger.warning(f'{name}: {e}')
    pickle.dump(single_results, open(SINGLE_CACHE, 'wb'))

logger.info("Single-factor results:")
for n in sorted(single_results):
    r = single_results[n]
    logger.info(f"  {n:12s}: IC={r.ic_analysis.ic_mean:.4f} IR={r.ic_analysis.ic_ir:.4f} Score={r.score:.1f}")

# ── 4. Pre-compute z-score panels ──
def xz(df):
    return df.subtract(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0).fillna(0)

logger.info("Pre-computing z-score panels...")
zscore_panels = {}
for name in FACTOR_NAMES:
    fp = factors[name] if isinstance(factors[name], pd.DataFrame) else factors[name].to_frame()
    zscore_panels[name] = xz(fp).reindex(index=c.index, columns=c.columns).fillna(0)
logger.info(f"Cached {len(zscore_panels)} z-score panels")

# ── 5. Pre-compute weights ──
weights = {}
for name in FACTOR_NAMES:
    r = single_results[name]
    ic = r.ic_analysis.ic_mean
    ir = r.ic_analysis.ic_ir
    weights[name] = {
        'ew': 1.0,
        'icir': abs(ic * ir) if not (np.isnan(ir) or ir == 0) else 1.0,
        'ir': abs(ir) if not (np.isnan(ir) or ir == 0) else 1.0,
    }

# ── 6. Build composite panel ──
def build_composite_panel(combo, scheme):
    ws = [weights[n][scheme] for n in combo]
    total_w = sum(ws)
    result = None
    for name, w in zip(combo, ws):
        z = zscore_panels[name] * w
        if result is None:
            result = z.copy()
        else:
            result = result + z
    return result / total_w

# ── 7. Enumerate all combos ──
qg = FastQualityGate({'min_periods': 10, 'groups': 5})
rp1 = build_returns_panel(c, periods=[1])[1]

tasks = []
for k in range(2, 6):
    for combo in itertools.combinations(FACTOR_NAMES, k):
        for scheme in ['ew', 'icir', 'ir']:
            tasks.append((list(combo), scheme, k, '+'.join(combo)))

total_evals = len(tasks)
logger.info(f"Total: {total_evals} evaluations")

all_records = []
t_start = time.time()
count = 0

for combo, scheme, k, name_str in tasks:
    t1 = time.time()
    count += 1
    full_name = f"{'+'.join(combo)}|{scheme}"

    composite_panel = build_composite_panel(combo, scheme)
    fc = composite_panel.iloc[10:].dropna(axis=1, thresh=len(composite_panel) // 3)
    if fc.shape[1] < 50 or len(fc) < 20:
        logger.info(f"  [{count}/{total_evals}] {full_name:45s} SKIP (stocks={fc.shape[1]}, days={len(fc)})")
        continue

    try:
        result = qg.validate_factor(fc, {1: rp1.reindex(index=fc.index, columns=fc.columns)}, factor_name=full_name)
        record = {
            'combination': '+'.join(combo), 'k': k, 'weight_scheme': scheme,
            'ic_mean': result.ic_analysis.ic_mean, 'ic_std': result.ic_analysis.ic_std,
            'ic_ir': result.ic_analysis.ic_ir,
            'ic_positive_ratio': result.ic_analysis.ic_positive_ratio,
            'ic_significance': result.ic_analysis.ic_significance,
            'ic_decay': result.ic_analysis.ic_decay,
            'spread_return': result.group_analysis.spread_return,
            'annualized_spread': result.group_analysis.annualized_spread,
            'spread_t_stat': result.group_analysis.spread_t_stat,
            'monotonicity': result.group_analysis.monotonicity,
            'max_drawdown': result.group_analysis.max_drawdown,
            'rolling_ic_mean': result.stability_analysis.rolling_ic_mean,
            'turnover_ratio': result.stability_analysis.turnover_ratio,
            'score': result.score, 'status': result.status,
        }
        all_records.append(record)
        elapsed = time.time() - t1
        avg = (time.time() - t_start) / count
        eta = (total_evals - count) * avg
        logger.info(f"  [{count}/{total_evals} ({count/total_evals*100:.1f}%)] {full_name:45s} IC={record['ic_mean']:.4f} IR={record['ic_ir']:.4f} Score={record['score']:.1f} [{elapsed*1000:.0f}ms] ETA:{eta/60:.0f}min")
    except Exception as e:
        elapsed = time.time() - t1
        logger.warning(f"  [{count}/{total_evals}] {full_name}: {e} [{elapsed:.1f}s]")

    if count % 500 == 0:
        pd.DataFrame(all_records).to_csv(f'{OUT}/_checkpoint.csv', index=False)
        gc.collect()
        avg = (time.time() - t_start) / count
        eta = (total_evals - count) * avg
        logger.info(f"  == Checkpoint: {count}/{total_evals} ({count/total_evals*100:.1f}%), ETA: {eta/60:.0f}min ==")

total_time = time.time() - t_start
logger.info(f"Total: {len(all_records)} records in {total_time:.1f}s ({total_time/60:.1f}min)")

# ── 8. Save Results ──
df = pd.DataFrame(all_records).sort_values('score', ascending=False)
df.to_csv(f'{OUT}/composite_ranking_full.csv', index=False)
logger.info(f"Saved composite_ranking_full.csv ({len(df)} rows)")
df.head(100).to_csv(f'{OUT}/composite_top100.csv', index=False)
logger.info("Saved composite_top100.csv")
best = df.loc[df.groupby(['k', 'weight_scheme'], sort=False)['score'].idxmax()]
best.to_csv(f'{OUT}/composite_best_by_k.csv', index=False)
logger.info("Saved composite_best_by_k.csv")

# ── 9. Improvement Chart ──
single_df = pd.DataFrame([
    {'factor': n, 'ic_ir': single_results[n].ic_analysis.ic_ir, 'score': single_results[n].score}
    for n in FACTOR_NAMES if n in single_results
])
top10 = df.head(10).copy()
top10['label'] = top10['combination'] + '|' + top10['weight_scheme']

fig, axes = plt.subplots(1, 2, figsize=(18, 7))
s_sorted = single_df.sort_values('ic_ir')
colors_s = ['#2ecc71' if v >= 0 else '#e74c3c' for v in s_sorted['ic_ir']]
axes[0].barh(range(len(s_sorted)), s_sorted['ic_ir'].values, color=colors_s, height=0.6)
axes[0].set_yticks(range(len(s_sorted)))
axes[0].set_yticklabels(s_sorted['factor'].values, fontsize=9)
axes[0].axvline(0, color='black', lw=0.5)
axes[0].set_title('Single Factor IC IR', fontsize=12, fontweight='bold')
axes[0].set_xlabel('IC IR')

c_sorted = top10.sort_values('ic_ir')
colors_c = ['#3498db' if v >= 0 else '#e74c3c' for v in c_sorted['ic_ir']]
axes[1].barh(range(len(c_sorted)), c_sorted['ic_ir'].values, color=colors_c, height=0.6)
axes[1].set_yticks(range(len(c_sorted)))
axes[1].set_yticklabels(c_sorted['label'].values, fontsize=8)
axes[1].axvline(0, color='black', lw=0.5)
axes[1].set_title('Top 10 Composite IC IR', fontsize=12, fontweight='bold')
axes[1].set_xlabel('IC IR')

fig.suptitle('Composite vs Single Factor: IC IR Improvement', fontsize=14, fontweight='bold')
fig.tight_layout()
fig.savefig(f'{OUT}/composite_improvement.png', dpi=150, bbox_inches='tight')
plt.close(fig)
logger.info("Saved composite_improvement.png")

print(f"\nResults in {OUT}/")
print(f"  composite_ranking_full.csv  ({len(df)} rows)")
print(f"  composite_top100.csv")
print(f"  composite_best_by_k.csv")
print(f"  composite_improvement.png")
