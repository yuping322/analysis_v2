"""
Composite Factor Module — 因子去重聚类 + 复合因子枚举 + 复合研究流程

Input: pre-computed factor panels and IC evaluation results
(not raw OHLCV — factor computation is done by analysis_v2.factors)

Provides:
- compute_correlation: time-series average Spearman rank correlation
- cluster_factors: hierarchical clustering with configurable distance
- fast_ic_eval_single: vectorized IC evaluation for a composite panel
- run_enumeration: parallel composite factor enumeration
- build_composite: weighted composite panel construction
- load_panels: load factor panels from cache
- run_composite_research: end-to-end composite factor research workflow
"""

from __future__ import annotations

import glob
import logging
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache

logger = logging.getLogger(__name__)

_OUT_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "..",
    "data_cache",
    "temp",
    "evaluation",
    "factor_pool_scan",
)
ALL_IC_CSV = os.path.join(_OUT_DIR, "all_factors_ic.csv")



from .builder import load_panels
from .clustering import cluster_factors, compute_correlation
from .evaluation import run_enumeration


def run_composite_research(
    cache_dir: str = "data_cache",
    start: str = "2025-05-01",
    end: str = "2026-04-30",
    icir_threshold: float = 0.1,
    corr_threshold: float = 0.5,
    max_k: int = 4,
):
    """Run composite factor research: cluster + enumerate.

    Returns (results_df, selected_factors_df)
    """
    OUT = _OUT_DIR
    os.makedirs(OUT, exist_ok=True)

    if not os.path.exists(ALL_IC_CSV):
        logger.error(f"Run fast_factor_pool.py first -- no results at {ALL_IC_CSV}")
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
        members.sort(
            key=lambda x: abs(float(ev[ev.factor == x].ic_ir.values[0])), reverse=True
        )
        cluster_map[cl] = members
    selected = sorted([cluster_map[cl][0] for cl in cluster_map])
    logger.info(f"Selected {len(selected)} factors (1 per cluster, {n_clusters} total)")

    sel_df = pd.DataFrame(
        {
            "factor": selected,
            "cluster": [
                cl
                for cl in sorted(cluster_map)
                for _ in cluster_map[cl]
                if _ in selected
            ],
        }
    )
    sel_df.to_csv(f"{OUT}/selected_factors.csv", index=False)
    logger.info(f"Saved selected factors to {OUT}/selected_factors.csv")

    for cl in sorted(cluster_map):
        members = cluster_map[cl]
        logger.info(
            f"  Cluster {cl:2d} ({len(members)}): top={members[0]} "
            f"|IC_IR|={abs(float(ev[ev.factor == members[0]].ic_ir.values[0])):.3f}"
        )

    logger.info("Pre-computing z-score panels...")

    def xz(dfx):
        return (
            dfx.subtract(dfx.mean(axis=1), axis=0)
            .div(dfx.std(axis=1).replace(0, np.nan), axis=0)
        )

    base2 = Path(cache_dir) / "market_data" / "daily"

    # Try FactorCache first
    try:
        ohlcv = FactorCache().load_market_panel(start, end)
        if ohlcv and "close" in ohlcv:
            c_panel = ohlcv["close"].sort_index().sort_index(axis=1).astype(float)
            c_panel.index = pd.to_datetime(c_panel.index)
            c_panel.index.name = "date"
            logger.info("Loaded close panel via FactorCache: %s", c_panel.shape)
            rets1 = c_panel.pct_change().shift(-1)
            trading_mask = c_panel.notna().rolling(60, min_periods=20).mean() >= 0.5
            eligible_symbols = list(c_panel.columns[trading_mask.any(axis=0)])
            rets1 = rets1[[s for s in eligible_symbols if s in rets1.columns]]

            zscore_panels = {}
            for name in selected:
                fp2 = panel_subset[name]
                if name in invert_set:
                    fp2 = -fp2
                zs = xz(fp2).reindex(index=c_panel.index, columns=c_panel.columns)
                zscore_panels[name] = zs[rets1.columns]
            # ... fall through to weights
    except Exception:
        logger.debug("FactorCache.close failed, falling back to file scan")

    # Fallback: manually scan stock_daily parquet
    sdirs = sorted(glob.glob(str(base2 / "stock_daily" / f"date=[{start[0]}]*")))
    sdirs = [d for d in sdirs if start <= d.split("date=")[1] <= end]
    dfs = []
    for d in sdirs:
        for fname in ("data_0.parquet", "data.parquet"):
            fp3 = os.path.join(d, fname)
            if os.path.exists(fp3):
                _df = pd.read_parquet(fp3, columns=["symbol", "close", "adjust"])
                _df["date"] = d.split("date=")[1]
                dfs.append(_df)
                break
    c_panel = (
        pd.concat(dfs, ignore_index=True)
        .query('adjust == "hfq"')  # single adjust type
        .drop_duplicates(subset=["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
        if dfs
        else None
    )
    if c_panel is None or c_panel.empty:
        logger.warning(
            "No stock_daily data available for z-score computation, skipping"
        )
        return None, sel_df
    rets1 = c_panel.pct_change().shift(-1)
    # PIT universe: keep symbols with sufficient trading history
    trading_mask = c_panel.notna().rolling(60, min_periods=20).mean() >= 0.5
    eligible_symbols = list(c_panel.columns[trading_mask.any(axis=0)])
    rets1 = rets1[[s for s in eligible_symbols if s in rets1.columns]]

    zscore_panels = {}
    for name in selected:
        fp2 = panel_subset[name]
        if name in invert_set:
            fp2 = -fp2
        zs = xz(fp2).reindex(index=c_panel.index, columns=c_panel.columns)
        zscore_panels[name] = zs[rets1.columns]

    weights = {}
    for name in selected:
        r = ev[ev.factor == name].iloc[0]
        ic, ir = r.ic_mean, r.ic_ir
        weights[name] = {
            "ew": 1.0,
            "icir": abs(ic * ir) if not (np.isnan(ir) or ir == 0) else 1.0,
            "ir": abs(ir) if not (np.isnan(ir) or ir == 0) else 1.0,
        }

    pickle.dump(
        {
            "zscore_panels": zscore_panels,
            "weights": weights,
            "selected": selected,
            "rets": rets1,
        },
        open(f"{OUT}/composite_data.pkl", "wb"),
        protocol=4,
    )
    logger.info(
        f"Saved composite data ({len(selected)} factors, {rets1.shape[1]} stocks)"
    )

    results_df = run_enumeration(selected, zscore_panels, weights, rets1, max_k=max_k)

    if results_df is not None and len(results_df) > 0:
        results_df.to_csv(f"{OUT}/expanded_composite_results.csv", index=False)
        results_df.head(100).to_csv(f"{OUT}/expanded_composite_top100.csv", index=False)
        best_by_k = results_df.loc[
            results_df.groupby(["k", "weight_scheme"])["score"].idxmax()
        ]
        best_by_k.to_csv(f"{OUT}/expanded_composite_best_by_k.csv", index=False)

        cols = [
            "combination",
            "k",
            "weight_scheme",
            "ic_mean",
            "ic_ir",
            "ic_pos_ratio",
            "annualized_spread",
            "spread_t_stat",
            "turnover",
            "score",
        ]
        pd.set_option("display.max_columns", 20)
        pd.set_option("display.width", 250)
        print("\nTop 20 by Score:")
        print(results_df[cols].head(20).to_string(index=False))
        print("\nSummary:")
        print(f"  Positive IC_IR: {(results_df.ic_ir > 0).sum()} / {len(results_df)}")
        print(f"  Best IC_IR: {results_df.ic_ir.max():.4f}")
        print(f"  Best Score: {results_df.score.max():.1f}")

    print(f"\nSaved to {OUT}/")
    return results_df, sel_df
