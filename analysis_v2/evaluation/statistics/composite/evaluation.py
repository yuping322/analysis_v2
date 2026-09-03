"""Composite factor enumeration utilities.

Internal module — prefer UnifiedEvaluator from evaluation.reporting.unified instead.

Input: pre-computed factor panels and IC evaluation results
(not raw OHLCV — factor computation is done by analysis_v2.factors).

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

import itertools
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core import ic_core
from analysis_v2.core.ic_core import cross_sectional_ic
from analysis_v2.core.metrics import annualized_return, max_drawdown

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


def fast_ic_eval_single(
    panel: pd.DataFrame,
    returns: pd.DataFrame,
    name_str: str = "",
    k: int = 0,
    scheme: str = "",
    min_dates: int = 10,
    min_stocks: int = 30,
) -> dict[str, Any] | None:
    """Evaluate a single composite factor panel.

    Vectorized rank IC, group return spread, decay, turnover scoring.

    Returns dict of metrics, or None if insufficient data.

    Note: this "score" is a fourth independent formula, alongside
    `quality_gate.QualityAnalyzer._calculate_score`,
    `enhanced_metrics.compute_enhanced_metrics`'s composite score, and the
    one that actually appears on certificates,
    `evaluation.statistics.scoring.FactorScorer` — deliberately not unified
    with them here: this is the fast composite-factor screening path (see
    module usage in factor_batch/composite pipelines) and needs to stay
    cheap over large candidate sets, unlike FactorScorer which expects a
    full QualityGateResult. Do not treat this score as equivalent to a
    UnifiedEvaluator certificate's grade.
    """
    common_d = panel.index.intersection(returns.index)
    common_s = panel.columns.intersection(returns.columns)
    f = panel.loc[common_d, common_s]
    r = returns.loc[common_d, common_s]
    if len(f) < min_dates or f.shape[1] < min_stocks:
        return None

    rank_ic = cross_sectional_ic(f, r, method="rank", min_stocks=10).dropna()

    if len(rank_ic) < min_dates:
        return None

    ic_mean = ic_core.ic_mean(rank_ic)
    ic_std = ic_core.ic_std(rank_ic)
    ic_ir = ic_core.ic_ir(rank_ic)
    ic_pos = ic_core.ic_positive_ratio(rank_ic)
    ic_sig = ic_core.ic_significance(rank_ic)
    ic_decay = ic_core.ic_decay(rank_ic)

    try:
        q = f.rank(axis=1, pct=True)
        q1m = q.apply(lambda x: x <= 0.2).astype(float).replace(0, np.nan)
        q5m = q.apply(lambda x: x > 0.8).astype(float).replace(0, np.nan)
        q1r = (r * q1m).sum(axis=1) / q1m.sum(axis=1)
        q5r = (r * q5m).sum(axis=1) / q5m.sum(axis=1)
        spread = (q5r - q1r).dropna()
        spr_mean = float(spread.mean())
        spr_ann = annualized_return(spread, 252)
        spr_se = spread.std(ddof=1) / np.sqrt(len(spread))
        spr_t = float(spr_mean / spr_se) if spr_se > 1e-10 else 0.0
        max_dd = max_drawdown(spread)
    except Exception:
        spr_mean = spr_ann = spr_t = max_dd = 0.0

    roll_ic_std = (
        float(rank_ic.rolling(60).std().mean())
        if len(rank_ic) >= 60
        else float(rank_ic.std(ddof=1))
    )
    pos_mean = f.abs().mean(axis=1).mean()
    turnover = (
        float(f.diff().abs().mean(axis=1).mean() / pos_mean)
        if pos_mean > 1e-10
        else 0.0
    )
    score = min(
        100,
        max(
            0,
            abs(ic_mean) * 200 * 0.35
            + abs(ic_ir) / 0.3 * 100 * 0.30
            + abs(spr_mean) * 10000 * 0.20
            + max(0, 100 - roll_ic_std * 200) * 0.15,
        ),
    )

    return {
        "combination": name_str,
        "k": k,
        "weight_scheme": scheme,
        "ic_mean": round(ic_mean, 6),
        "ic_ir": round(ic_ir, 6),
        "ic_pos_ratio": round(ic_pos, 4),
        "ic_pvalue": round(ic_sig, 6),
        "spread_return": round(spr_mean, 8),
        "annualized_spread": round(spr_ann, 6),
        "spread_t_stat": round(spr_t, 4),
        "max_drawdown": round(max_dd, 6),
        "ic_decay": round(ic_decay, 6),
        "turnover": round(turnover, 4),
        "n_dates": len(rank_ic),
        "n_stocks": f.shape[1],
        "score": round(score, 4),
    }


_worker_zs = None
_worker_w = None
_worker_rets = None


def _init_worker(zs, w, rets):
    global _worker_zs, _worker_w, _worker_rets
    _worker_zs = zs
    _worker_w = w
    _worker_rets = rets


def _eval_worker(args):
    combo, scheme, k = args
    global _worker_zs, _worker_w, _worker_rets
    zs, w, rets = _worker_zs, _worker_w, _worker_rets
    name_str = "+".join(combo)
    try:
        ws = [w[n][scheme] for n in combo]
        tw = sum(ws)
        cp = None
        for name, wx in zip(combo, ws, strict=False):
            z = zs[name] * wx
            cp = z.copy() if cp is None else cp + z
        cp = cp / tw
        return fast_ic_eval_single(cp, rets, name_str=name_str, k=k, scheme=scheme)
    except Exception:
        return None


def run_enumeration(
    selected_factors: list[str],
    zscore_panels: dict[str, pd.DataFrame],
    weights: dict[str, dict[str, float]],
    returns: pd.DataFrame,
    min_k: int = 2,
    max_k: int = 4,
    n_workers: int | None = None,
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
    tasks = []
    for k in range(min_k, max_k + 1):
        for combo in itertools.combinations(selected_factors, k):
            for scheme in ["ew", "icir", "ir"]:
                tasks.append((list(combo), scheme, k))

    total = len(tasks)
    logger.info(
        f"Enumeration: {total} combos (k={min_k}~{max_k}, 3 schemes, {len(selected_factors)} factors)"
    )

    results = []
    t_start = time.time()
    n_workers = n_workers or min(os.cpu_count() or 4, 10)

    if sys.platform == "darwin":
        n_workers = 1
        logger.info("Using single-threaded enumeration (macOS)...")
    else:
        logger.info(f"Using {n_workers} worker processes...")

    if n_workers == 1:
        # Single-threaded fallback for macOS
        _init_worker(zscore_panels, weights, returns)
        for i, t in enumerate(tasks, 1):
            r = _eval_worker(t)
            if r:
                results.append(r)
            if i % 2000 == 0 or i == total or i == 1:
                pct = i / total * 100
                rate = i / (time.time() - t_start)
                logger.info(
                    f"  [{i}/{total}] {pct:.0f}% ({rate:.0f}/s, {len(results)} OK)"
                )
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(zscore_panels, weights, returns),
        ) as ex:
            fut_map = {ex.submit(_eval_worker, t): t for t in tasks}
            for i, fut in enumerate(as_completed(fut_map), 1):
                r = fut.result()
                if r:
                    results.append(r)
                if i % 2000 == 0 or i == total or i == 1:
                    pct = i / total * 100
                    rate = i / (time.time() - t_start)
                    logger.info(
                        f"  [{i}/{total}] {pct:.0f}% ({rate:.0f}/s, {len(results)} OK)"
                    )

    df = pd.DataFrame(results)
    if len(df) > 0:
        df = df.sort_values("score", ascending=False).reset_index(drop=True)

    elapsed = time.time() - t_start
    logger.info(f"Enumeration complete: {len(df)} combos in {elapsed:.0f}s")
    return df
