"""
Composite Factor Module — 因子去重聚类 + 复合因子枚举

Input: pre-computed factor panels and IC evaluation results
(not raw OHLCV — factor computation is done by analysis_v2.factors)

Provides:
- compute_correlation: time-series average Spearman rank correlation
- cluster_factors: hierarchical clustering with configurable distance
- fast_ic_eval_single: vectorized IC evaluation for a composite panel
- run_enumeration: parallel composite factor enumeration
- build_composite: weighted composite panel construction
"""

from __future__ import annotations

import itertools
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats, cluster
from scipy.spatial.distance import squareform

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------

def compute_correlation(
    panels: Dict[str, pd.DataFrame],
    invert_set: Optional[set] = None,
    sample_date_step: int = 3,
    sample_stocks: int = 400,
) -> Tuple[List[str], np.ndarray]:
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
        x_std = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-10)
        corr_sum += x_std @ x_std.T / (x.shape[1] - 1)

    corr = corr_sum / n_dates
    np.fill_diagonal(corr, 1.0)

    logger.info(f"Correlation matrix computed ({time.time() - t0:.1f}s)")
    return names, corr


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def cluster_factors(
    names: List[str],
    corr: np.ndarray,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Hierarchical clustering based on correlation distance.

    Distance = 1 - |correlation|.  Clusters are formed by cutting the
    dendrogram at distance = 1 - threshold.

    Args:
        names: factor names (used only for logging)
        corr: correlation matrix (n_factors x n_factors)
        threshold: correlation threshold (0.5 means |rho| >= 0.5 → same cluster)

    Returns:
        (cluster_labels, linkage_matrix)
    """
    dist = 1 - np.abs(corr)
    dist = np.clip(dist, 0, 2)
    np.fill_diagonal(dist, 0)
    condensed = squareform(dist)
    linkage = cluster.hierarchy.average(condensed)
    clusters = cluster.hierarchy.fcluster(linkage, 1 - threshold, criterion='distance')

    n_clusters = len(set(clusters))
    logger.info(f"Clusters at threshold={threshold}: {n_clusters}")
    return clusters, linkage


# ---------------------------------------------------------------------------
# Single composite evaluation
# ---------------------------------------------------------------------------

def fast_ic_eval_single(
    panel: pd.DataFrame,
    returns: pd.DataFrame,
    ranked_rets: Optional[pd.DataFrame] = None,
    name_str: str = "",
    k: int = 0,
    scheme: str = "",
    min_dates: int = 10,
    min_stocks: int = 30,
) -> Optional[Dict[str, Any]]:
    """Evaluate a single composite factor panel.

    Vectorized rank IC, group return spread, decay, turnover scoring.

    Returns dict of metrics, or None if insufficient data.
    """
    common_d = panel.index.intersection(returns.index)
    common_s = panel.columns.intersection(returns.columns)
    f = panel.loc[common_d, common_s]
    r = returns.loc[common_d, common_s]
    if len(f) < min_dates or f.shape[1] < min_stocks:
        return None

    if ranked_rets is not None:
        rr = ranked_rets.loc[common_d, common_s]
        rank_ic = f.rank(axis=1).corrwith(rr, axis=1).dropna()
    else:
        rank_ic = f.rank(axis=1).corrwith(r.rank(axis=1), axis=1).dropna()

    if len(rank_ic) < min_dates:
        return None

    ic_mean = float(rank_ic.mean())
    ic_std = float(rank_ic.std(ddof=1))
    ic_ir = ic_mean / ic_std if ic_std > 1e-10 else 0.0
    ic_pos = float((rank_ic > 0).mean())
    ic_sig = float(stats.ttest_1samp(rank_ic, 0)[1])
    ic_decay = float(rank_ic.autocorr()) if len(rank_ic) > 5 else 0.0

    try:
        q = f.rank(axis=1, pct=True)
        q1m = q.apply(lambda x: x <= 0.2).astype(float).replace(0, np.nan)
        q5m = q.apply(lambda x: x > 0.8).astype(float).replace(0, np.nan)
        q1r = (r * q1m).sum(axis=1) / q1m.sum(axis=1)
        q5r = (r * q5m).sum(axis=1) / q5m.sum(axis=1)
        spread = (q5r - q1r).dropna()
        spr_mean = float(spread.mean())
        spr_ann = spr_mean * 252
        spr_se = spread.std(ddof=1) / np.sqrt(len(spread))
        spr_t = float(spr_mean / spr_se) if spr_se > 1e-10 else 0.0
        max_dd = float((1 + spread).cumprod().div((1 + spread).cumprod().cummax()).sub(1).min())
    except Exception:
        spr_mean = spr_ann = spr_t = max_dd = 0.0

    roll_ic_std = float(rank_ic.rolling(60).std().mean()) if len(rank_ic) >= 60 else float(rank_ic.std(ddof=1))
    pos_mean = f.abs().mean(axis=1).mean()
    turnover = float(f.diff().abs().mean(axis=1).mean() / pos_mean) if pos_mean > 1e-10 else 0.0
    score = min(100, max(0, abs(ic_mean) * 200 * 0.35 + abs(ic_ir) / 0.3 * 100 * 0.30
                         + abs(spr_mean) * 10000 * 0.20 + max(0, 100 - roll_ic_std * 200) * 0.15))

    return {
        'combination': name_str, 'k': k, 'weight_scheme': scheme,
        'ic_mean': round(ic_mean, 6), 'ic_ir': round(ic_ir, 6),
        'ic_pos_ratio': round(ic_pos, 4),
        'ic_pvalue': round(ic_sig, 6),
        'spread_return': round(spr_mean, 8),
        'annualized_spread': round(spr_ann, 6),
        'spread_t_stat': round(spr_t, 4),
        'max_drawdown': round(max_dd, 6),
        'ic_decay': round(ic_decay, 6),
        'turnover': round(turnover, 4),
        'n_dates': len(rank_ic), 'n_stocks': f.shape[1],
        'score': round(score, 4),
    }


# ---------------------------------------------------------------------------
# Composite panel building
# ---------------------------------------------------------------------------

def build_composite(
    combo: Sequence[str],
    scheme: str,
    zscore_panels: Dict[str, pd.DataFrame],
    weights: Dict[str, Dict[str, float]],
) -> pd.DataFrame:
    """Build a weighted composite from z-score normalized factor panels."""
    ws = [weights[n][scheme] for n in combo]
    total_w = sum(ws)
    result = None
    for name, w in zip(combo, ws):
        z = zscore_panels[name] * w
        result = z.copy() if result is None else result + z
    return result / total_w


# ---------------------------------------------------------------------------
# Parallel enumeration
# ---------------------------------------------------------------------------

_worker_zs = None
_worker_w = None
_worker_rets = None
_worker_rr = None


def _init_worker(zs, w, rets, rr):
    global _worker_zs, _worker_w, _worker_rets, _worker_rr
    _worker_zs = zs
    _worker_w = w
    _worker_rets = rets
    _worker_rr = rr


def _eval_worker(args):
    combo, scheme, k = args
    global _worker_zs, _worker_w, _worker_rets, _worker_rr
    zs, w, rets, rr = _worker_zs, _worker_w, _worker_rets, _worker_rr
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


def run_enumeration(
    selected_factors: List[str],
    zscore_panels: Dict[str, pd.DataFrame],
    weights: Dict[str, Dict[str, float]],
    returns: pd.DataFrame,
    min_k: int = 2,
    max_k: int = 4,
    n_workers: Optional[int] = None,
) -> pd.DataFrame:
    """Enumerate all K-factor combinations with EW/ICIR/IR weighting.

    Uses ProcessPoolExecutor for parallel evaluation.

    Args:
        selected_factors: list of factor names to consider
        zscore_panels: {name: z-score DataFrame}
        weights: {name: {scheme: weight_val}}
        returns: forward return panel
        min_k: minimum number of factors in a combo
        max_k: maximum number of factors in a combo
        n_workers: number of worker processes (default: cpu_count)

    Returns:
        DataFrame sorted by score descending
    """
    logger.info("Pre-ranking returns...")
    ranked_rets = returns.rank(axis=1)

    tasks = []
    for k in range(min_k, max_k + 1):
        for combo in itertools.combinations(selected_factors, k):
            for scheme in ['ew', 'icir', 'ir']:
                tasks.append((list(combo), scheme, k))

    total = len(tasks)
    logger.info(f"Enumeration: {total} combos (k={min_k}~{max_k}, 3 schemes, {len(selected_factors)} factors)")

    results = []
    t_start = time.time()
    n_workers = n_workers or min(os.cpu_count() or 4, 10)

    logger.info(f"Using {n_workers} worker processes...")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(zscore_panels, weights, returns, ranked_rets),
    ) as ex:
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

    elapsed = time.time() - t_start
    logger.info(f"Enumeration complete: {len(df)} combos in {elapsed:.0f}s")
    return df
