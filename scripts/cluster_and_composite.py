"""
Step 2: 因子去重 (相关性聚类) + Step 3: 扩大复合扫描

从 fast_factor_pool 的结果中:
  a. |IC_IR| > threshold 的因子纳入候选池
  b. 负 IC_IR 取反 (乘 -1)
  c. 计算截面 rank 相关矩阵 → 层次聚类 → 每簇取最优
  d. 在精简池上跑全量 composite 枚举

用法:
    python scripts/cluster_and_composite.py
    python scripts/cluster_and_composite.py --icir-threshold 0.1 --max-clusters 25
"""
import sys, os, time, glob, pickle, itertools, argparse, logging, gc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
from scipy import stats, cluster
from scipy.spatial.distance import squareform
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('cluster_composite')

OUT = os.path.join(os.path.dirname(__file__), '..', 'evaluation_results', 'factor_pool_scan')
os.makedirs(OUT, exist_ok=True)

# Cached from Step 1
ALL_IC_CSV = os.path.join(OUT, 'all_factors_ic.csv')
PANEL_CACHE = os.path.join(OUT, 'panels.pkl')


def load_panels(cache_dir, start, end):
    """重新加载因子 panels (与 fast_factor_pool 相同逻辑)"""
    t0 = time.time()
    base = Path(cache_dir) / "market_data" / "daily"

    # OHLCV
    sdirs = sorted(glob.glob(str(base / "stock_daily" / f"date=[{start[0]}]*")))
    sdirs = [d for d in sdirs if start <= d.split("date=")[1] <= end]
    logger.info(f"Loading {len(sdirs)} stock_daily dirs...")
    dfs = []
    for d in sdirs:
        f = os.path.join(d, "data_0.parquet")
        if os.path.exists(f):
            date_str = d.split("date=")[1]
            df = pd.read_parquet(f, columns=["symbol","open","high","low","close","volume","amount"])
            df["date"] = date_str
            dfs.append(df)
    ohlcv = pd.concat(dfs, ignore_index=True)

    # Valuation
    vdirs = sorted(glob.glob(str(base / "stock_valuation" / f"date=[{start[0]}]*")))
    vdirs = [d for d in vdirs if start <= d.split("date=")[1] <= end]
    vdfs = []
    for d in vdirs:
        df = pd.read_parquet(os.path.join(d, "data.parquet"), columns=["symbol","pe_ratio","market_cap"])
        df["date"] = d.split("date=")[1]
        vdfs.append(df)
    val = pd.concat(vdfs, ignore_index=True) if vdfs else None

    def pivot(df, col):
        return df.pivot_table(index="date", columns="symbol", values=col).sort_index().astype(float)

    c = pivot(ohlcv, "close")
    o = pivot(ohlcv, "open")
    h = pivot(ohlcv, "high")
    l = pivot(ohlcv, "low")
    v = pivot(ohlcv, "volume")
    a = pivot(ohlcv, "amount")
    rets = c.pct_change()

    avg_close = c.mean().sort_values(ascending=False)
    top = avg_close.head(800).index
    c = c[top]; o = o[top]; h = h[top]; l = l[top]; v = v[top]; a = a[top]
    rets = rets[top]

    pe = pivot(val, "pe_ratio").reindex(index=c.index, columns=c.columns) if val is not None and "pe_ratio" in val.columns else None
    mc = pivot(val, "market_cap").reindex(index=c.index, columns=c.columns) if val is not None and "market_cap" in val.columns else None

    # Build panels (same as fast_factor_pool)
    panels = {}
    def reg(name, panel):
        if panel is None: return
        if not isinstance(panel, pd.DataFrame):
            panel = panel.to_frame()
        panel = panel.reindex(index=c.index, columns=c.columns).fillna(0)
        panels[name] = panel

    def safe_div(a, b):
        return a.div(b.replace(0, np.nan)).fillna(0)

    if mc is not None:
        reg('size', np.log(mc.replace(0, np.nan)).fillna(0))
    reg('vwap_rat', (c / safe_div(a, v) - 1).fillna(0))
    reg('ma20_bias', (c / c.rolling(20).mean() - 1).fillna(0))
    reg('vol_20', rets.rolling(20, min_periods=10).std().fillna(0))
    reg('skew_60', rets.rolling(60, min_periods=20).skew().fillna(0))
    reg('kurt_60', rets.rolling(60, min_periods=20).kurt().fillna(0))
    reg('dvol_20', safe_div(a, a.rolling(20, min_periods=10).mean()).fillna(0))
    reg('vma_20', safe_div(v, v.rolling(20, min_periods=10).mean()).fillna(0))
    reg('mom_20', c.pct_change(20).fillna(0))
    gain14 = rets.where(rets > 0, 0).rolling(14).mean()
    loss14 = (-rets.where(rets < 0, 0)).rolling(14).mean().replace(0, np.nan)
    reg('rsi_14', (100 - 100 / (1 + safe_div(gain14, loss14))).fillna(50))
    reg('body', safe_div(abs(c - o), (h - l)))
    if pe is not None:
        reg('ep', (1.0 / pe.replace([np.inf, -np.inf, 0], np.nan)).fillna(0))
    reg('mf_net', (-rets * v).fillna(0))

    for w in [5, 10, 20, 60, 120]:
        ma = c.rolling(w).mean()
        reg(f'ma_{w}', ma); reg(f'bias_{w}', (c / ma - 1).fillna(0))
        reg(f'ema_{w}', c.ewm(span=w, adjust=False).mean())
        reg(f'vol_ma_{w}', v.rolling(w).mean()); reg(f'amount_ma_{w}', a.rolling(w).mean())

    for w in [5, 10, 20, 60, 120]:
        reg(f'volatility_{w}', rets.rolling(w, min_periods=max(5, w//4)).std().fillna(0))
    reg('atr_14', (h - l).rolling(14).mean().fillna(0))
    reg('atr_6', (h - l).rolling(6).mean().fillna(0))

    for w in [3, 5, 10, 20, 60, 120]:
        reg(f'momentum_{w}', c.pct_change(w).fillna(0))
    for w in [6, 12, 20, 60]:
        reg(f'roc_{w}', c.pct_change(w).fillna(0))

    for w in [6, 14, 20]:
        g = rets.where(rets > 0, 0).rolling(w).mean()
        l2 = (-rets.where(rets < 0, 0)).rolling(w).mean().replace(0, np.nan)
        reg(f'rsi_{w}', (100 - 100 / (1 + safe_div(g, l2))).fillna(50))

    e12, e26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    dif = e12 - e26; dea = dif.ewm(span=9).mean()
    reg('macd_dif', dif); reg('macd_dea', dea); reg('macd_hist', (2*(dif-dea)))

    reg('vwap', safe_div(a, v)); reg('volume_ratio', safe_div(v, v.rolling(5).mean()))
    reg('amount_ratio', safe_div(a, a.rolling(5).mean()))
    for w in [60, 120]:
        reg(f'dvol_{w}', safe_div(a, a.rolling(w, min_periods=max(10, w//6)).mean()))

    tp = (h + l + c) / 3; raw_mf = tp * v
    pos_mf = raw_mf.where(rets > 0, 0).rolling(14).sum()
    neg_mf = raw_mf.where(rets < 0, 0).rolling(14).sum()
    reg('mfi_14', (100 - 100 / (1 + safe_div(pos_mf, neg_mf))).fillna(50))
    reg('cmf_20', ((tp - tp.rolling(20).mean()) * v).rolling(20).sum().div(v.rolling(20).sum().replace(0, np.nan)).fillna(0))

    obv = (v * np.sign(rets.fillna(0))).cumsum()
    reg('obv', obv); reg('obv_ma_20', obv.rolling(20).mean())

    hl_s = (h - l).replace(0, np.nan)
    reg('body_ratio', safe_div(abs(c - o), h - l))
    reg('upper_shadow', safe_div(h - np.maximum(c, o), h - l))
    reg('lower_shadow', safe_div(np.minimum(c, o) - l, h - l))
    reg('close_location', safe_div(c - l, h - l))

    for w in [1, 5, 10, 20]:
        reg(f'log_return_{w}', np.log(c / c.shift(1)).rolling(w).sum())
        reg(f'return_{w}', c.pct_change(w))

    for w in [20, 60, 120]:
        reg(f'skew_{w}', rets.rolling(w, min_periods=max(10, w//3)).skew())
        reg(f'kurt_{w}', rets.rolling(w, min_periods=max(10, w//3)).kurt())

    tp2 = (h + l + c) / 3
    sma_tp = tp2.rolling(20).mean()
    mad_tp = tp2.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    reg('cci_20', safe_div(tp2 - sma_tp, 0.015 * mad_tp))

    reg('corr_cv_20', np.log(c/c.shift(1)).rolling(20).corr(np.log(v/v.shift(1)).fillna(0)))
    reg('corr_cv_60', np.log(c/c.shift(1)).rolling(60).corr(np.log(v/v.shift(1)).fillna(0)))

    for w in [20, 60, 120]:
        reg(f'sharpe_{w}', safe_div(rets.rolling(w).mean(), rets.rolling(w).std()))

    def aroon(c, w):
        up = c.rolling(w).apply(lambda x: (w-1-x.values.argmax())/(w-1)*100 if len(x)==w else np.nan, raw=False)
        dn = c.rolling(w).apply(lambda x: (w-1-x.values.argmin())/(w-1)*100 if len(x)==w else np.nan, raw=False)
        return up, dn
    for w in [14, 25]:
        au, ad = aroon(c, w)
        reg(f'aroon_up_{w}', au); reg(f'aroon_down_{w}', ad)
        reg(f'aroon_osc_{w}', (au - ad).fillna(0))

    t1 = c.ewm(span=12).mean(); t2 = t1.ewm(span=12).mean(); t3 = t2.ewm(span=12).mean()
    reg('trix', t3.pct_change())

    for w in [14, 20]:
        hh = h.rolling(w).max(); ll = l.rolling(w).min()
        reg(f'williams_r_{w}', safe_div(hh - c, hh - ll) * -100)

    for w in [20, 60, 120]:
        hh=c.rolling(w).max(); ll=c.rolling(w).min()
        reg(f'dist_high_{w}', safe_div(hh-c, c)); reg(f'dist_low_{w}', safe_div(c-ll, ll))

    reg('vol_ratio_20', safe_div(v, v.rolling(20).mean()))
    reg('turnover_ratio', safe_div(v, v.rolling(252).mean()))

    if pe is not None:
        reg('pe_inv', (1.0 / pe.replace([np.inf, -np.inf, 0], np.nan)).fillna(0))
        reg('pe_log', np.log(pe.replace(0, np.nan).clip(lower=1)).fillna(0))

    # Also load cached factor parquets
    base_f = Path(cache_dir) / "factors"
    if base_f.exists():
        yr_dirs = sorted(glob.glob(str(base_f / "2025/0[5-9]*/factors.parquet")) +
                        glob.glob(str(base_f / "2025/1[0-2]*/factors.parquet")) +
                        glob.glob(str(base_f / "2026/0[1-4]*/factors.parquet")))
        fdfs = []
        for f in sorted(yr_dirs):
            try: fdfs.append(pd.read_parquet(f))
            except: pass
        if fdfs:
            fdf = pd.concat(fdfs, ignore_index=True).drop_duplicates(subset=["date","symbol"])
            raw_cols = {"date","symbol"} | {c for c in fdf.columns if c.startswith("raw_") or
                c in ("agriculture_forestry_fishery","mining","chemical","steel","nonferrous_metals",
                "electronics","automobile","household_appliances","food_beverage","textile_apparel",
                "light_manufacturing","pharmaceutical_biotech","utilities","transportation","real_estate",
                "retail_trade","social_services","banking","nonbank_finance","building_materials",
                "building_decoration","power_equipment","national_defense","computer","media",
                "communications","machinery","environmental_protection")}
            cached_cols = [c for c in fdf.columns if c not in raw_cols]
            for col in cached_cols:
                if col not in panels:
                    pivot = fdf.pivot_table(index="date", columns="symbol", values=col)
                    pivot.index = pd.to_datetime(pivot.index)
                    pivot = pivot.reindex(index=c.index, columns=c.columns).fillna(0)
                    panels[col] = pivot
            logger.info(f"Loaded {len(cached_cols)} cached factors")

    logger.info(f"Total panels: {len(panels)} ({time.time()-t0:.1f}s)")
    return panels


def compute_correlation(panels, invert_list):
    """向量化计算因子截面相关矩阵 (按日期取秩后计算 Pearson 相关, 再平均)"""
    logger.info(f"Computing correlation matrix ({len(panels)} factors)...")
    t0 = time.time()
    names = sorted(panels.keys())
    n = len(names)

    # 采样日期和股票加速
    sample_dates = sorted(panels[names[0]].index)[::3]  # 每 3 天取 1 天
    sample_stocks = min(400, panels[names[0]].shape[1])

    # 收集所有 panel 的 rank 值 (date × stocks, stacked per factor)
    rank_mats = []
    for ni in names:
        pi = panels[ni].loc[sample_dates]
        pi = -pi if ni in invert_list else pi
        # 只取前 sample_stocks 个常见股票
        common = pi.notna().sum().nlargest(sample_stocks).index
        r = pi[common].rank(axis=1)
        rank_mats.append(r.values)  # (n_dates, n_stocks)

    # 向量化计算: 对每个日期计算因子相关矩阵
    n_dates = len(sample_dates)
    corr_sum = np.zeros((n, n))
    for d in range(n_dates):
        x = np.array([rm[d] for rm in rank_mats])  # (n_factors, n_stocks)
        # Pearson correlation on ranks = Spearman
        x_std = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-10)
        corr_sum += x_std @ x_std.T / (x.shape[1] - 1)

    corr = corr_sum / n_dates
    np.fill_diagonal(corr, 1.0)

    logger.info(f"Correlation matrix computed ({time.time()-t0:.1f}s)")
    return names, corr


def cluster_factors(names, corr, threshold=0.5):
    """层次聚类, threshold=1-correlation 作为链接距离"""
    dist = 1 - np.abs(corr)
    dist = np.clip(dist, 0, 2)
    np.fill_diagonal(dist, 0)
    condensed = squareform(dist)
    linkage = cluster.hierarchy.average(condensed)
    clusters = cluster.hierarchy.fcluster(linkage, 1 - threshold, criterion='distance')
    return clusters, linkage


def run_composite_research(cache_dir, start, end, icir_threshold=0.1, corr_threshold=0.5, max_k=4):
    """Run composite factor research: cluster + enumerate.

    Returns (results_df, selected_factors_df)
    """
    # 1. Load evaluation results
    if not os.path.exists(ALL_IC_CSV):
        logger.error(f"Run fast_factor_pool.py first — no results at {ALL_IC_CSV}")
        return None, None
    ev = pd.read_csv(ALL_IC_CSV)
    logger.info(f"Loaded {len(ev)} evaluation results")

    # 2. Filter candidates
    candidates = ev[ev.ic_ir.abs() > icir_threshold].copy()
    logger.info(f"Candidates with |IC_IR|>{icir_threshold}: {len(candidates)}")

    # 3. Load factor panels
    panels = load_panels(cache_dir, start, end)

    # 4. Build candidate panels
    factor_names = [c for c in candidates.factor.tolist() if c in panels]
    logger.info(f"Available in panels: {len(factor_names)}/{len(candidates)}")
    invert_set = {c for c in factor_names if ev[ev.factor == c].ic_ir.values[0] < 0}
    logger.info(f"Factors to invert: {len(invert_set)}")

    # 5. Correlation matrix
    names_list = factor_names
    panel_subset = {n: panels[n] for n in names_list}
    names, corr_mat = compute_correlation(panel_subset, invert_set)

    # 6. Clustering
    clusters, linkage = cluster_factors(names, corr_mat, corr_threshold)
    n_clusters = len(set(clusters))
    logger.info(f"Clusters at threshold={corr_threshold}: {n_clusters}")

    # 7. Select 1 factor per cluster (keep ALL clusters)
    ic_map = {ev[ev.factor == n].ic_ir.abs().values[0]: n for n in names}
    cluster_map = {}
    for cl in sorted(set(clusters)):
        members = [names[i] for i in range(len(names)) if clusters[i] == cl]
        members.sort(key=lambda x: abs(float(ev[ev.factor==x].ic_ir.values[0])), reverse=True)
        cluster_map[cl] = members
    selected = sorted([cluster_map[cl][0] for cl in cluster_map])
    logger.info(f"Selected {len(selected)} factors (1 per cluster, {n_clusters} total)")

    # Save selected factors
    sel_df = pd.DataFrame({'factor': selected, 'cluster': [cl for cl in sorted(cluster_map) for _ in cluster_map[cl] if _ in selected]})
    sel_df.to_csv(f'{OUT}/selected_factors.csv', index=False)
    logger.info(f"Saved selected factors to {OUT}/selected_factors.csv")

    for cl in sorted(cluster_map):
        members = cluster_map[cl]
        logger.info(f"  Cluster {cl:2d} ({len(members)}): top={members[0]} |IC_IR|={abs(float(ev[ev.factor==members[0]].ic_ir.values[0])):.3f}")

    # 8. Prepare z-score panels + weights for composite enumeration
    logger.info("Pre-computing z-score panels...")
    def xz(dfx):
        return dfx.subtract(dfx.mean(axis=1), axis=0).div(dfx.std(axis=1).replace(0, np.nan), axis=0).fillna(0)

    base2 = Path(cache_dir) / "market_data" / "daily"
    sdirs = sorted(glob.glob(str(base2 / "stock_daily" / f"date=[{start[0]}]*")))
    sdirs = [d for d in sdirs if start <= d.split("date=")[1] <= end]
    dfs = []
    for d in sdirs:
        fp3 = os.path.join(d, "data_0.parquet")
        if os.path.exists(fp3):
            _df = pd.read_parquet(fp3, columns=["symbol","close"])
            _df["date"] = d.split("date=")[1]
            dfs.append(_df)
    c_panel = pd.concat(dfs, ignore_index=True).pivot_table(index="date", columns="symbol", values="close").sort_index().astype(float)
    rets1 = c_panel.pct_change().shift(-1)
    # Downsample stocks for speed (top 400 by market cap)
    avg_c = c_panel.mean().sort_values(ascending=False)
    rets1 = rets1[avg_c.head(400).index.intersection(rets1.columns)]

    zscore_panels = {}
    for name in selected:
        fp2 = panel_subset[name]
        if name in invert_set:
            fp2 = -fp2
        zs = xz(fp2).reindex(index=c_panel.index, columns=c_panel.columns).fillna(0)
        zscore_panels[name] = zs[rets1.columns]

    weights = {}
    for name in selected:
        r = ev[ev.factor == name].iloc[0]
        ic, ir = r.ic_mean, r.ic_ir
        weights[name] = {'ew': 1.0, 'icir': abs(ic*ir) if not (np.isnan(ir) or ir==0) else 1.0, 'ir': abs(ir) if not (np.isnan(ir) or ir==0) else 1.0}

    pickle.dump({'zscore_panels': zscore_panels, 'weights': weights, 'selected': selected, 'rets': rets1},
                open(f'{OUT}/composite_data.pkl', 'wb'), protocol=4)
    logger.info(f"Saved composite data ({len(selected)} factors, {rets1.shape[1]} stocks)")

    # 9. Run enumeration
    results_df = run_enumeration(selected, zscore_panels, weights, rets1, ev, max_k)

    return results_df, sel_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache-dir', default='data_cache')
    parser.add_argument('--start', default='2025-05-01')
    parser.add_argument('--end', default='2026-04-30')
    parser.add_argument('--icir-threshold', type=float, default=0.1, help='|IC_IR| threshold for candidates')
    parser.add_argument('--corr-threshold', type=float, default=0.5, help='Correlation threshold for clustering')
    parser.add_argument('--max-factors', type=int, default=30, help='Max factors to keep per cluster')
    args = parser.parse_args()

    run_composite_research(
        args.cache_dir, args.start, args.end,
        args.icir_threshold, args.corr_threshold
    )
    print("\nComposite research complete.")


def build_composite(combo, scheme, zscore_panels, weights):
    ws = [weights[n][scheme] for n in combo]
    total_w = sum(ws)
    result = None
    for name, w in zip(combo, ws):
        z = zscore_panels[name] * w
        result = z.copy() if result is None else result + z
    return result / total_w


# ── ProcessPoolExecutor worker globals ──
_WORKER_ZS = None
_WORKER_W = None
_WORKER_RETS = None
_WORKER_RR = None

def _init_worker(zs, w, rets, rr):
    global _WORKER_ZS, _WORKER_W, _WORKER_RETS, _WORKER_RR
    _WORKER_ZS = zs
    _WORKER_W = w
    _WORKER_RETS = rets
    _WORKER_RR = rr

def _eval_worker(args):
    combo, scheme, k = args
    zs, w, rets, rr = _WORKER_ZS, _WORKER_W, _WORKER_RETS, _WORKER_RR
    name_str = '+'.join(combo)
    try:
        ws = [w[n][scheme] for n in combo]
        tw = sum(ws)
        cp = None
        for name, wx in zip(combo, ws):
            z = zs[name] * wx
            cp = z.copy() if cp is None else cp + z
        cp = cp / tw
        return fast_ic_eval_single(cp, rets, rr, name_str, k, scheme)
    except Exception:
        return None


def run_enumeration(selected, zscore_panels, weights, rets1, ev, max_k=4):
    """Composite enumeration with parallel execution"""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import itertools

    logger.info("Pre-ranking returns...")
    ranked_rets = rets1.rank(axis=1)

    tasks = []
    for k in range(2, max_k + 1):
        for combo in itertools.combinations(selected, k):
            for scheme in ['ew', 'icir', 'ir']:
                tasks.append((list(combo), scheme, k))

    total = len(tasks)
    logger.info(f"Enumeration: {total} combos (k=2~{max_k}, 3 schemes, {len(selected)} factors)")

    results = []
    t_start = time.time()
    n_workers = min(os.cpu_count() or 4, 10)
    logger.info(f"Using {n_workers} worker processes...")
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker,
                             initargs=(zscore_panels, weights, rets1, ranked_rets)) as ex:
        fut_map = {ex.submit(_eval_worker, t): t for t in tasks}
        for i, fut in enumerate(as_completed(fut_map), 1):
            r = fut.result()
            if r:
                results.append(r)
            if i % 2000 == 0 or i == total or i == 1:
                pct = i / total * 100
                rate = i / (time.time() - t_start)
                logger.info(f"  [{i}/{total}] {pct:.0f}% ({rate:.0f}/s, {len(results)} OK)")

    df = pd.DataFrame(results)
    if len(df) > 0:
        df = df.sort_values('score', ascending=False).reset_index(drop=True)
        df.to_csv(f'{OUT}/expanded_composite_results.csv', index=False)
        df.head(100).to_csv(f'{OUT}/expanded_composite_top100.csv', index=False)
        best_by_k = df.loc[df.groupby(['k', 'weight_scheme'])['score'].idxmax()]
        best_by_k.to_csv(f'{OUT}/expanded_composite_best_by_k.csv', index=False)

    elapsed = time.time() - t_start
    print(f"\n{'='*90}")
    print(f"EXPANDED COMPOSITE — {len(df)} combos in {elapsed:.0f}s")
    print(f"{'='*90}")
    if len(df) > 0:
        cols = ['combination', 'k', 'weight_scheme', 'ic_mean', 'ic_ir', 'ic_pos_ratio', 'annualized_spread', 'spread_t_stat', 'turnover', 'score']
        pd.set_option('display.max_columns', 20)
        pd.set_option('display.width', 250)
        print(f"\nTop 20 by Score:")
        print(df[cols].head(20).to_string(index=False))
        print(f"\nTop 10 by IC_IR (positive):")
        pos = df[df.ic_ir > 0].nlargest(10, 'ic_ir')
        print(pos[cols].to_string(index=False))
        print(f"\nSummary:")
        print(f"  Positive IC_IR: {(df.ic_ir > 0).sum()} / {len(df)}")
        print(f"  IC_IR > 0.1: {(df.ic_ir > 0.1).sum()} / {len(df)}")
        print(f"  IC_IR > 0.2: {(df.ic_ir > 0.2).sum()} / {len(df)}")
        print(f"  Best IC_IR: {df.ic_ir.max():.4f}")
        print(f"  Best Score: {df.score.max():.1f}")
    print(f"\nSaved to {OUT}/")
    return df


def fast_ic_eval_single(panel, returns, ranked_rets=None, name_str='', k=0, scheme='', min_dates=10):
    """Evaluate a single composite panel (ranked_rets pre-computed for speed)"""
    common_d = panel.index.intersection(returns.index)
    common_s = panel.columns.intersection(returns.columns)
    f = panel.loc[common_d, common_s]
    r = returns.loc[common_d, common_s]
    if len(f) < min_dates or f.shape[1] < 30:
        return None
    if ranked_rets is not None:
        rr = ranked_rets.loc[common_d, common_s]
        rank_ic = f.rank(axis=1).corrwith(rr, axis=1).dropna()
    else:
        rank_ic = f.rank(axis=1).corrwith(r.rank(axis=1), axis=1).dropna()
    if len(rank_ic) < min_dates:
        return None

    ic_mean = float(rank_ic.mean()); ic_std = float(rank_ic.std(ddof=1))
    ic_ir = ic_mean / ic_std if ic_std > 1e-10 else 0.0
    ic_pos = float((rank_ic > 0).mean()); ic_sig = float(stats.ttest_1samp(rank_ic, 0)[1])
    ic_decay = float(rank_ic.autocorr()) if len(rank_ic) > 5 else 0.0

    try:
        q = f.rank(axis=1, pct=True)
        q1m = q.apply(lambda x: x <= 0.2).astype(float).replace(0, np.nan)
        q5m = q.apply(lambda x: x > 0.8).astype(float).replace(0, np.nan)
        q1r = (r * q1m).sum(axis=1) / q1m.sum(axis=1)
        q5r = (r * q5m).sum(axis=1) / q5m.sum(axis=1)
        spread = (q5r - q1r).dropna()
        spr_mean = float(spread.mean()); spr_ann = spr_mean * 252
        spr_se = spread.std(ddof=1) / np.sqrt(len(spread))
        spr_t = float(spr_mean / spr_se) if spr_se > 1e-10 else 0.0
        max_dd = float((1 + spread).cumprod().div((1 + spread).cumprod().cummax()).sub(1).min())
    except Exception:
        spr_mean = spr_ann = spr_t = max_dd = 0.0

    roll_ic_std = float(rank_ic.rolling(60).std().mean()) if len(rank_ic) >= 60 else float(rank_ic.std(ddof=1))
    pos_mean = f.abs().mean(axis=1).mean()
    turnover = float(f.diff().abs().mean(axis=1).mean() / pos_mean) if pos_mean > 1e-10 else 0.0
    score = min(100, max(0, abs(ic_mean)*200*0.35 + abs(ic_ir)/0.3*100*0.30 + abs(spr_mean)*10000*0.20 + max(0, 100-roll_ic_std*200)*0.15))

    return {'combination': name_str, 'k': k, 'weight_scheme': scheme,
        'ic_mean': round(ic_mean, 6), 'ic_ir': round(ic_ir, 6), 'ic_pos_ratio': round(ic_pos, 4),
        'ic_pvalue': round(ic_sig, 6), 'spread_return': round(spr_mean, 8),
        'annualized_spread': round(spr_ann, 6), 'spread_t_stat': round(spr_t, 4),
        'max_drawdown': round(max_dd, 6), 'ic_decay': round(ic_decay, 6),
        'turnover': round(turnover, 4), 'n_dates': len(rank_ic), 'n_stocks': f.shape[1],
        'score': round(score, 4)}


if __name__ == '__main__':
    main()
