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
import itertools
import logging
import os
import pickle
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import cluster, stats
from scipy.spatial.distance import squareform

logger = logging.getLogger(__name__)

_OUT_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "data_cache",
    "temp",
    "evaluation",
    "factor_pool_scan",
)
ALL_IC_CSV = os.path.join(_OUT_DIR, "all_factors_ic.csv")


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------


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

    logger.info(f"Correlation matrix computed ({time.time() - t0:.1f}s)")
    return names, corr


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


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
    np.fill_diagonal(dist, 0)
    condensed = squareform(dist)
    linkage = cluster.hierarchy.average(condensed)
    clusters = cluster.hierarchy.fcluster(linkage, 1 - threshold, criterion="distance")

    n_clusters = len(set(clusters))
    logger.info(f"Clusters at threshold={threshold}: {n_clusters}")
    return clusters, linkage


# ---------------------------------------------------------------------------
# Single composite evaluation
# ---------------------------------------------------------------------------


def fast_ic_eval_single(
    panel: pd.DataFrame,
    returns: pd.DataFrame,
    ranked_rets: pd.DataFrame | None = None,
    name_str: str = "",
    k: int = 0,
    scheme: str = "",
    min_dates: int = 10,
    min_stocks: int = 30,
) -> dict[str, Any] | None:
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
        max_dd = float(
            (1 + spread).cumprod().div((1 + spread).cumprod().cummax()).sub(1).min()
        )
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


# ---------------------------------------------------------------------------
# Composite panel building
# ---------------------------------------------------------------------------


def build_composite(
    combo: Sequence[str],
    scheme: str,
    zscore_panels: dict[str, pd.DataFrame],
    weights: dict[str, dict[str, float]],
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
    name_str = "+".join(combo)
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
    logger.info("Pre-ranking returns...")
    ranked_rets = returns.rank(axis=1)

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
        _init_worker(zscore_panels, weights, returns, ranked_rets)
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
                    logger.info(
                        f"  [{i}/{total}] {pct:.0f}% ({rate:.0f}/s, {len(results)} OK)"
                    )

    df = pd.DataFrame(results)
    if len(df) > 0:
        df = df.sort_values("score", ascending=False).reset_index(drop=True)

    elapsed = time.time() - t_start
    logger.info(f"Enumeration complete: {len(df)} combos in {elapsed:.0f}s")
    return df


# ---------------------------------------------------------------------------
# Factor panels loading
# ---------------------------------------------------------------------------


def load_panels(cache_dir, start, end):
    """Load factor panels (compatible with legacy format)."""
    t0 = time.time()
    base = Path(cache_dir) / "market_data" / "daily"

    sdirs = sorted(glob.glob(str(base / "stock_daily" / f"date=[{start[0]}]*")))
    sdirs = [d for d in sdirs if start <= d.split("date=")[1] <= end]
    logger.info(f"Loading {len(sdirs)} stock_daily dirs...")
    dfs = []
    for d in sdirs:
        for fname in ("data_0.parquet", "data.parquet"):
            f = os.path.join(d, fname)
            if os.path.exists(f):
                date_str = d.split("date=")[1]
                df = pd.read_parquet(
                    f,
                    columns=[
                        "symbol",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                        "amount",
                    ],
                )
                df["date"] = date_str
                dfs.append(df)
                break
    ohlcv = pd.concat(dfs, ignore_index=True) if dfs else None

    vdirs = sorted(glob.glob(str(base / "stock_valuation" / f"date=[{start[0]}]*")))
    vdirs = [d for d in vdirs if start <= d.split("date=")[1] <= end]
    vdfs = []
    for d in vdirs:
        date_str = d.split("date=")[1]
        for fname in (
            "data.parquet",
            "part_0000.parquet",
            "part_0001.parquet",
            "part_0002.parquet",
            "part_0003.parquet",
            "part_0004.parquet",
        ):
            fpath = os.path.join(d, fname)
            if os.path.exists(fpath):
                df = pd.read_parquet(
                    fpath, columns=["symbol", "pe_ratio", "market_cap"]
                )
                df["date"] = date_str
                vdfs.append(df)
                break
    val = pd.concat(vdfs, ignore_index=True) if vdfs else None

    def pivot(df, col):
        return (
            df.pivot_table(index="date", columns="symbol", values=col)
            .sort_index()
            .astype(float)
        )

    c = pivot(ohlcv, "close")
    o = pivot(ohlcv, "open")
    h = pivot(ohlcv, "high")
    l = pivot(ohlcv, "low")
    v = pivot(ohlcv, "volume")
    a = pivot(ohlcv, "amount")
    rets = c.pct_change()

    avg_close = c.mean().sort_values(ascending=False)
    top = avg_close.head(800).index
    c = c[top]
    o = o[top]
    h = h[top]
    l = l[top]
    v = v[top]
    a = a[top]
    rets = rets[top]

    pe = (
        pivot(val, "pe_ratio").reindex(index=c.index, columns=c.columns)
        if val is not None and "pe_ratio" in val.columns
        else None
    )
    mc = (
        pivot(val, "market_cap").reindex(index=c.index, columns=c.columns)
        if val is not None and "market_cap" in val.columns
        else None
    )

    panels = {}

    def reg(name, panel):
        if panel is None:
            return
        if not isinstance(panel, pd.DataFrame):
            panel = panel.to_frame()
        panel = panel.reindex(index=c.index, columns=c.columns).fillna(0)
        panels[name] = panel

    def safe_div(a, b):
        return a.div(b.replace(0, np.nan)).fillna(0)

    if mc is not None:
        reg("size", np.log(mc.replace(0, np.nan)).fillna(0))
    reg("vwap_rat", (c / safe_div(a, v) - 1).fillna(0))
    reg("ma20_bias", (c / c.rolling(20).mean() - 1).fillna(0))
    reg("vol_20", rets.rolling(20, min_periods=10).std().fillna(0))
    reg("skew_60", rets.rolling(60, min_periods=20).skew().fillna(0))
    reg("kurt_60", rets.rolling(60, min_periods=20).kurt().fillna(0))
    reg("dvol_20", safe_div(a, a.rolling(20, min_periods=10).mean()).fillna(0))
    reg("vma_20", safe_div(v, v.rolling(20, min_periods=10).mean()).fillna(0))
    reg("mom_20", c.pct_change(20).fillna(0))
    gain14 = rets.where(rets > 0, 0).rolling(14).mean()
    loss14 = (-rets.where(rets < 0, 0)).rolling(14).mean().replace(0, np.nan)
    reg("rsi_14", (100 - 100 / (1 + safe_div(gain14, loss14))).fillna(50))
    reg("body", safe_div(abs(c - o), (h - l)))
    if pe is not None:
        reg("ep", (1.0 / pe.replace([np.inf, -np.inf, 0], np.nan)).fillna(0))
    reg("mf_net", (-rets * v).fillna(0))

    for w in [5, 10, 20, 60, 120]:
        ma = c.rolling(w).mean()
        reg(f"ma_{w}", ma)
        reg(f"bias_{w}", (c / ma - 1).fillna(0))
        reg(f"ema_{w}", c.ewm(span=w, adjust=False).mean())
        reg(f"vol_ma_{w}", v.rolling(w).mean())
        reg(f"amount_ma_{w}", a.rolling(w).mean())

    for w in [5, 10, 20, 60, 120]:
        reg(
            f"volatility_{w}",
            rets.rolling(w, min_periods=max(5, w // 4)).std().fillna(0),
        )
    reg("atr_14", (h - l).rolling(14).mean().fillna(0))
    reg("atr_6", (h - l).rolling(6).mean().fillna(0))

    for w in [3, 5, 10, 20, 60, 120]:
        reg(f"momentum_{w}", c.pct_change(w).fillna(0))
    for w in [6, 12, 20, 60]:
        reg(f"roc_{w}", c.pct_change(w).fillna(0))

    for w in [6, 14, 20]:
        g = rets.where(rets > 0, 0).rolling(w).mean()
        l2 = (-rets.where(rets < 0, 0)).rolling(w).mean().replace(0, np.nan)
        reg(f"rsi_{w}", (100 - 100 / (1 + safe_div(g, l2))).fillna(50))

    e12, e26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    dif = e12 - e26
    dea = dif.ewm(span=9).mean()
    reg("macd_dif", dif)
    reg("macd_dea", dea)
    reg("macd_hist", (2 * (dif - dea)))

    reg("vwap", safe_div(a, v))
    reg("volume_ratio", safe_div(v, v.rolling(5).mean()))
    reg("amount_ratio", safe_div(a, a.rolling(5).mean()))
    for w in [60, 120]:
        reg(f"dvol_{w}", safe_div(a, a.rolling(w, min_periods=max(10, w // 6)).mean()))

    tp = (h + l + c) / 3
    raw_mf = tp * v
    pos_mf = raw_mf.where(rets > 0, 0).rolling(14).sum()
    neg_mf = raw_mf.where(rets < 0, 0).rolling(14).sum()
    reg("mfi_14", (100 - 100 / (1 + safe_div(pos_mf, neg_mf))).fillna(50))
    reg(
        "cmf_20",
        ((tp - tp.rolling(20).mean()) * v)
        .rolling(20)
        .sum()
        .div(v.rolling(20).sum().replace(0, np.nan))
        .fillna(0),
    )

    obv = (v * np.sign(rets.fillna(0))).cumsum()
    reg("obv", obv)
    reg("obv_ma_20", obv.rolling(20).mean())

    hl_s = (h - l).replace(0, np.nan)
    reg("body_ratio", safe_div(abs(c - o), h - l))
    reg("upper_shadow", safe_div(h - np.maximum(c, o), h - l))
    reg("lower_shadow", safe_div(np.minimum(c, o) - l, h - l))
    reg("close_location", safe_div(c - l, h - l))

    for w in [1, 5, 10, 20]:
        reg(f"log_return_{w}", np.log(c / c.shift(1)).rolling(w).sum())
        reg(f"return_{w}", c.pct_change(w))

    for w in [20, 60, 120]:
        reg(f"skew_{w}", rets.rolling(w, min_periods=max(10, w // 3)).skew())
        reg(f"kurt_{w}", rets.rolling(w, min_periods=max(10, w // 3)).kurt())

    tp2 = (h + l + c) / 3
    sma_tp = tp2.rolling(20).mean()
    mad_tp = tp2.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    reg("cci_20", safe_div(tp2 - sma_tp, 0.015 * mad_tp))

    reg(
        "corr_cv_20",
        np.log(c / c.shift(1)).rolling(20).corr(np.log(v / v.shift(1)).fillna(0)),
    )
    reg(
        "corr_cv_60",
        np.log(c / c.shift(1)).rolling(60).corr(np.log(v / v.shift(1)).fillna(0)),
    )

    for w in [20, 60, 120]:
        reg(f"sharpe_{w}", safe_div(rets.rolling(w).mean(), rets.rolling(w).std()))

    def aroon(c, w):
        up = c.rolling(w).apply(
            lambda x: (w - 1 - x.values.argmax()) / (w - 1) * 100
            if len(x) == w
            else np.nan,
            raw=False,
        )
        dn = c.rolling(w).apply(
            lambda x: (w - 1 - x.values.argmin()) / (w - 1) * 100
            if len(x) == w
            else np.nan,
            raw=False,
        )
        return up, dn

    for w in [14, 25]:
        au, ad = aroon(c, w)
        reg(f"aroon_up_{w}", au)
        reg(f"aroon_down_{w}", ad)
        reg(f"aroon_osc_{w}", (au - ad).fillna(0))

    t1 = c.ewm(span=12).mean()
    t2 = t1.ewm(span=12).mean()
    t3 = t2.ewm(span=12).mean()
    reg("trix", t3.pct_change())

    for w in [14, 20]:
        hh = h.rolling(w).max()
        ll = l.rolling(w).min()
        reg(f"williams_r_{w}", safe_div(hh - c, hh - ll) * -100)

    for w in [20, 60, 120]:
        hh = c.rolling(w).max()
        ll = c.rolling(w).min()
        reg(f"dist_high_{w}", safe_div(hh - c, c))
        reg(f"dist_low_{w}", safe_div(c - ll, ll))

    reg("vol_ratio_20", safe_div(v, v.rolling(20).mean()))
    reg("turnover_ratio", safe_div(v, v.rolling(252).mean()))

    if pe is not None:
        reg("pe_inv", (1.0 / pe.replace([np.inf, -np.inf, 0], np.nan)).fillna(0))
        reg("pe_log", np.log(pe.replace(0, np.nan).clip(lower=1)).fillna(0))

    base_f = Path(cache_dir) / "factors"
    if base_f.exists():
        yr_dirs = sorted(
            glob.glob(str(base_f / "2025/0[5-9]*/factors.parquet"))
            + glob.glob(str(base_f / "2025/1[0-2]*/factors.parquet"))
            + glob.glob(str(base_f / "2026/0[1-4]*/factors.parquet"))
        )
        fdfs = []
        for f in sorted(yr_dirs):
            try:
                fdfs.append(pd.read_parquet(f))
            except Exception:
                pass
        if fdfs:
            fdf = pd.concat(fdfs, ignore_index=True).drop_duplicates(
                subset=["date", "symbol"]
            )
            raw_cols = {"date", "symbol"} | {
                c
                for c in fdf.columns
                if c.startswith("raw_")
                or c
                in (
                    "agriculture_forestry_fishery",
                    "mining",
                    "chemical",
                    "steel",
                    "nonferrous_metals",
                    "electronics",
                    "automobile",
                    "household_appliances",
                    "food_beverage",
                    "textile_apparel",
                    "light_manufacturing",
                    "pharmaceutical_biotech",
                    "utilities",
                    "transportation",
                    "real_estate",
                    "retail_trade",
                    "social_services",
                    "banking",
                    "nonbank_finance",
                    "building_materials",
                    "building_decoration",
                    "power_equipment",
                    "national_defense",
                    "computer",
                    "media",
                    "communications",
                    "machinery",
                    "environmental_protection",
                )
            }
            cached_cols = [c for c in fdf.columns if c not in raw_cols]
            for col in cached_cols:
                if col not in panels:
                    pivot = fdf.pivot_table(index="date", columns="symbol", values=col)
                    pivot.index = pd.to_datetime(pivot.index)
                    pivot = pivot.reindex(index=c.index, columns=c.columns).fillna(0)
                    panels[col] = pivot
            logger.info(f"Loaded {len(cached_cols)} cached factors")

    logger.info(f"Total panels: {len(panels)} ({time.time() - t0:.1f}s)")
    return panels


# ---------------------------------------------------------------------------
# End-to-end composite research workflow
# ---------------------------------------------------------------------------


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
            .fillna(0)
        )

    base2 = Path(cache_dir) / "market_data" / "daily"
    sdirs = sorted(glob.glob(str(base2 / "stock_daily" / f"date=[{start[0]}]*")))
    sdirs = [d for d in sdirs if start <= d.split("date=")[1] <= end]
    dfs = []
    for d in sdirs:
        for fname in ("data_0.parquet", "data.parquet"):
            fp3 = os.path.join(d, fname)
            if os.path.exists(fp3):
                _df = pd.read_parquet(fp3, columns=["symbol", "close"])
                _df["date"] = d.split("date=")[1]
                dfs.append(_df)
                break
    c_panel = (
        pd.concat(dfs, ignore_index=True)
        .pivot_table(index="date", columns="symbol", values="close")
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
