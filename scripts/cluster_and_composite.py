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

注意:
  因子 panels 的加载 (load_panels) 仍保留在此脚本中以兼容现有数据格式;
  新的因子计算应通过 FactorAPI (analysis_v2.factors) 获取, 避免重复实现。
"""
import sys, os, time, glob, pickle, itertools, argparse, logging, gc
from pathlib import Path

import pandas as pd
import numpy as np
from scipy import stats
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('cluster_composite')

from analysis_v2.evaluation.composite import (
    compute_correlation,
    cluster_factors,
    run_enumeration,
    fast_ic_eval_single,
    build_composite as build_composite_panel,
)

OUT = os.path.join(os.path.dirname(__file__), '..', 'evaluation_results', 'factor_pool_scan')
os.makedirs(OUT, exist_ok=True)

ALL_IC_CSV = os.path.join(OUT, 'all_factors_ic.csv')


def load_panels(cache_dir, start, end):
    """加载因子 panels (兼容旧格式, 新项目应使用 FactorAPI)."""
    t0 = time.time()
    base = Path(cache_dir) / "market_data" / "daily"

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


def run_composite_research(cache_dir, start, end, icir_threshold=0.1, corr_threshold=0.5, max_k=4):
    """Run composite factor research: cluster + enumerate.

    Returns (results_df, selected_factors_df)
    """
    if not os.path.exists(ALL_IC_CSV):
        logger.error(f"Run fast_factor_pool.py first — no results at {ALL_IC_CSV}")
        return None, None
    ev = pd.read_csv(ALL_IC_CSV)
    logger.info(f"Loaded {len(ev)} evaluation results")

    candidates = ev[ev.ic_ir.abs() > icir_threshold].copy()
    logger.info(f"Candidates with |IC_IR|>{icir_threshold}: {len(candidates)}")

    panels = load_panels(cache_dir, start, end)

    factor_names = [c for c in candidates.factor.tolist() if c in panels]
    logger.info(f"Available in panels: {len(factor_names)}/{len(candidates)}")
    invert_set = {c for c in factor_names if ev[ev.factor == c].ic_ir.values[0] < 0}
    logger.info(f"Factors to invert: {len(invert_set)}")

    names_list = factor_names
    panel_subset = {n: panels[n] for n in names_list}
    names, corr_mat = compute_correlation(panel_subset, invert_set)

    clusters, linkage = cluster_factors(names, corr_mat, corr_threshold)
    n_clusters = len(set(clusters))
    logger.info(f"Clusters at threshold={corr_threshold}: {n_clusters}")

    cluster_map = {}
    for cl in sorted(set(clusters)):
        members = [names[i] for i in range(len(names)) if clusters[i] == cl]
        members.sort(key=lambda x: abs(float(ev[ev.factor==x].ic_ir.values[0])), reverse=True)
        cluster_map[cl] = members
    selected = sorted([cluster_map[cl][0] for cl in cluster_map])
    logger.info(f"Selected {len(selected)} factors (1 per cluster, {n_clusters} total)")

    sel_df = pd.DataFrame({'factor': selected, 'cluster': [cl for cl in sorted(cluster_map) for _ in cluster_map[cl] if _ in selected]})
    sel_df.to_csv(f'{OUT}/selected_factors.csv', index=False)
    logger.info(f"Saved selected factors to {OUT}/selected_factors.csv")

    for cl in sorted(cluster_map):
        members = cluster_map[cl]
        logger.info(f"  Cluster {cl:2d} ({len(members)}): top={members[0]} |IC_IR|={abs(float(ev[ev.factor==members[0]].ic_ir.values[0])):.3f}")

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

    # 9. Run enumeration (via analysis_v2.evaluation.composite — no factor recomputation)
    results_df = run_enumeration(selected, zscore_panels, weights, rets1, max_k=max_k)

    # Save enumeration results
    if results_df is not None and len(results_df) > 0:
        results_df.to_csv(f'{OUT}/expanded_composite_results.csv', index=False)
        results_df.head(100).to_csv(f'{OUT}/expanded_composite_top100.csv', index=False)
        best_by_k = results_df.loc[results_df.groupby(['k', 'weight_scheme'])['score'].idxmax()]
        best_by_k.to_csv(f'{OUT}/expanded_composite_best_by_k.csv', index=False)

        cols = ['combination', 'k', 'weight_scheme', 'ic_mean', 'ic_ir', 'ic_pos_ratio', 'annualized_spread', 'spread_t_stat', 'turnover', 'score']
        pd.set_option('display.max_columns', 20)
        pd.set_option('display.width', 250)
        print(f"\nTop 20 by Score:")
        print(results_df[cols].head(20).to_string(index=False))
        print(f"\nSummary:")
        print(f"  Positive IC_IR: {(results_df.ic_ir > 0).sum()} / {len(results_df)}")
        print(f"  Best IC_IR: {results_df.ic_ir.max():.4f}")
        print(f"  Best Score: {results_df.score.max():.1f}")

    print(f"\nSaved to {OUT}/")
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
    return build_composite_panel(combo, scheme, zscore_panels, weights)


if __name__ == '__main__':
    main()
