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

import logging
import os
import time

import numpy as np
import pandas as pd
from scipy import cluster
from scipy.spatial.distance import squareform

logger = logging.getLogger(__name__)

_OUT_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "data_cache",
    "temp",
    "evaluation",
    "factor_pool_scan",
)
ALL_IC_CSV = os.path.join(_OUT_DIR, "all_factors_ic.csv")


def compute_correlation(
    panels: dict[str, pd.DataFrame],
    invert_set: set | None = None,
    sample_date_step: int = 3,
    sample_stocks: int = 400,
) -> tuple[list[str], np.ndarray]:
    """Compute time-series average Spearman rank correlation between factors.

    Args:
        panels: {factor_name: DataFrame[index=date, columns=symbol]}
        invert_set: set of factor names whose sign should be flipped
        sample_date_step: take every N-th date for speed
        sample_stocks: use top N most-covered stocks

    Returns:
        (names, corr_matrix) where names aligns with corr_matrix axes
    """
    logger.info(f"Computing correlation matrix ({len(panels)} factors)...")
    t0 = time.time()

    invert_set = invert_set or set()
    names = sorted(panels.keys())
    n = len(names)

    if n == 0:
        logger.warning(
            "compute_correlation: no factor panels provided -- returning empty"
        )
        return [], np.zeros((0, 0))

    sample_dates = sorted(panels[names[0]].index)[::sample_date_step]
    sample_stocks = min(sample_stocks, panels[names[0]].shape[1])

    rank_mats = []
    for ni in names:
        pi = panels[ni].loc[sample_dates]
        pi = -pi if ni in invert_set else pi
        common = pi.notna().sum().nlargest(sample_stocks).index
        r = pi[common].rank(axis=1)
        rank_mats.append(r.values)

    n_dates = len(sample_dates)
    corr_sum = np.zeros((n, n))
    for d in range(n_dates):
        x = np.array([rm[d] for rm in rank_mats])
        x_std = (x - x.mean(axis=1, keepdims=True)) / (
            x.std(axis=1, keepdims=True) + 1e-10
        )
        corr_sum += x_std @ x_std.T / (x.shape[1] - 1)

    corr = corr_sum / n_dates
    np.fill_diagonal(corr, 1.0)
    corr = (corr + corr.T) / 2  # enforce exact symmetry for scipy.squareform

    logger.info(f"Correlation matrix computed ({time.time() - t0:.1f}s)")
    return names, corr


def cluster_factors(
    names: list[str],
    corr: np.ndarray,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Hierarchical clustering based on correlation distance.

    Distance = 1 - |correlation|.  Clusters are formed by cutting the
    dendrogram at distance = 1 - threshold.

    Args:
        names: factor names (used only for logging)
        corr: correlation matrix (n_factors x n_factors)
        threshold: correlation threshold (0.5 means |rho| >= 0.5 -> same cluster)

    Returns:
        (cluster_labels, linkage_matrix)
    """
    dist = 1 - np.abs(corr)
    dist = np.clip(dist, 0, 2)
    dist = np.nan_to_num(dist, nan=0.0)
    dist = (dist + dist.T) / 2  # enforce exact symmetry
    np.fill_diagonal(dist, 0)
    condensed = squareform(dist)
    linkage = cluster.hierarchy.average(condensed)
    clusters = cluster.hierarchy.fcluster(linkage, 1 - threshold, criterion="distance")

    n_clusters = len(set(clusters))
    logger.info(f"Clusters at threshold={threshold}: {n_clusters}")
    return clusters, linkage
