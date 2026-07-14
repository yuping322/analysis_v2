"""组合因子优化器 — 权重扰动 / OLS / 门控 / 低相关筛选

纯函数（无 I/O），评估委托 FactorEval，数据加载委托 FactorCache。
"""

from __future__ import annotations

import logging
from typing import Any, Literal

import numpy as np
import pandas as pd

from analysis_v2.evaluation.statistics import FactorEval

logger = logging.getLogger(__name__)


# ── 权重扰动 ──


def perturb_weights(
    base_weights: dict[str, float],
    scales: list[float] = (0.8, 1.0, 1.2),
    factors: list[str] | None = None,
    *,
    seed: int | None = None,
) -> list[dict[str, float]]:
    """生成权重变体：每个因子 × 每个 scale，L1 归一化"""
    if not base_weights:
        return []
    target = sorted(factors if factors is not None else list(base_weights.keys()))
    target = [f for f in target if f in base_weights]
    if len(target) <= 1:
        return []

    orig_l1 = sum(abs(v) for v in base_weights.values())
    if orig_l1 <= 0:
        return []

    rng = np.random.default_rng(seed) if seed is not None else None
    _ = rng

    variants = []
    for f in target:
        for s in scales:
            new = {k: v * (s if k == f else 1.0) for k, v in base_weights.items()}
            l1 = sum(abs(v) for v in new.values())
            if l1 > 0:
                variants.append({k: v * orig_l1 / l1 for k, v in new.items()})
    return variants


def perturb_weights_random(
    base_weights: dict[str, float],
    n_iterations: int,
    *,
    noise: float = 0.15,
    seed: int | None = None,
) -> list[dict[str, float]]:
    """随机乘性抖动 ±noise，L1 归一化"""
    if not 0 <= noise <= 1:
        raise ValueError(f"noise must be in [0, 1], got {noise}")
    if n_iterations < 0:
        raise ValueError(f"n_iterations must be >= 0, got {n_iterations}")
    if not base_weights or n_iterations == 0:
        return []

    keys = list(base_weights.keys())
    base_arr = np.array([base_weights[k] for k in keys], dtype=float)
    orig_l1 = float(np.abs(base_arr).sum())
    if orig_l1 <= 0:
        return []

    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_iterations):
        jitter = rng.uniform(1.0 - noise, 1.0 + noise, size=len(keys))
        new_arr = base_arr * jitter
        new_l1 = float(np.abs(new_arr).sum())
        if new_l1 > 0:
            new_arr = new_arr * (orig_l1 / new_l1)
            out.append({k: float(v) for k, v in zip(keys, new_arr)})
    return out


# ── 组合合成 ──


def build_composite(
    factor_panels: dict[str, pd.DataFrame], weights: dict[str, float]
) -> pd.DataFrame:
    """加权求和，自动对齐 date×symbol 交集"""
    common = [k for k in weights if k in factor_panels]
    if not common:
        raise ValueError("No overlap between factor_panels and weights")

    idx, cols = None, None
    for k in common:
        p = factor_panels[k]
        idx = p.index if idx is None else idx.intersection(p.index)
        cols = p.columns if cols is None else cols.intersection(p.columns)

    result = None
    for k in common:
        term = factor_panels[k].loc[idx, cols] * weights[k]
        result = term.copy() if result is None else result + term
    return result if result is not None else pd.DataFrame(index=idx, columns=cols)


def gated_composite(
    factor_panels: dict[str, pd.DataFrame],
    weights: dict[str, float],
    gate_factor: str,
    gated_factors: list[str],
    *,
    threshold: float = 0.0,
    null_when: Literal["below", "above"] = "below",
) -> pd.DataFrame:
    """条件门控：gate_factor 低于/高于 threshold 时置零 gated_factors"""
    if gate_factor not in factor_panels:
        raise KeyError(f"gate_factor '{gate_factor}' not in factor_panels")
    gate = factor_panels[gate_factor]
    masked = dict(factor_panels)
    for f in gated_factors:
        if f not in factor_panels or f not in weights:
            continue
        p = factor_panels[f]
        mask = gate > threshold if null_when == "below" else gate < threshold
        masked[f] = p.where(mask, 0.0)
    return build_composite(masked, weights)


# ── OLS 集成 ──


def ols_ensemble(
    factor_panels: dict[str, pd.DataFrame],
    target: pd.DataFrame,
    *,
    method: Literal["ols", "ridge", "nonneg"] = "ols",
    alpha: float = 1.0,
) -> dict[str, float]:
    """截面 OLS：target ~ Σ w_i * factor_i"""
    if not factor_panels:
        raise ValueError("factor_panels is empty")
    names = list(factor_panels.keys())
    idx, cols = target.index, target.columns
    for n in names:
        idx = idx.intersection(factor_panels[n].index)
        cols = cols.intersection(factor_panels[n].columns)

    X = np.column_stack([factor_panels[n].loc[idx, cols].values.ravel() for n in names])
    y = target.loc[idx, cols].values.ravel()
    mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[mask], y[mask]
    if len(y) < 10:
        raise ValueError(f"Only {len(y)} valid rows after NaN drop")

    if method == "ols":
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    elif method == "ridge":
        from sklearn.linear_model import Ridge

        model = Ridge(alpha=alpha).fit(X, y)
        coef = model.coef_
    elif method == "nonneg":
        from scipy.optimize import nnls

        coef, _ = nnls(X, y)
    else:
        raise ValueError(f"method must be 'ols' | 'ridge' | 'nonneg', got {method!r}")
    return {n: float(w) for n, w in zip(names, coef)}


# ── 低相关选择 ──


def select_low_correlation(
    factor_panels: dict[str, pd.DataFrame],
    ic_scores: dict[str, float],
    *,
    min_ic: float = 0.02,
    max_corr: float = 0.70,
    method: Literal["spearman", "pearson"] = "spearman",
) -> list[str]:
    """贪心法选低相关高 IC 子集"""
    cand = [f for f in factor_panels if f in ic_scores and abs(ic_scores[f]) >= min_ic]
    cand.sort(key=lambda f: (-abs(ic_scores[f]), f))
    if not cand:
        return []

    def _avg_corr(a: pd.DataFrame, b: pd.DataFrame) -> float:
        idx = a.index.intersection(b.index)
        cols = a.columns.intersection(b.columns)
        a, b = a.loc[idx, cols], b.loc[idx, cols]
        if method == "spearman":
            a, b = a.rank(axis=1), b.rank(axis=1)
        cov = (
            (a - a.mean(axis=1).values[:, None]) * (b - b.mean(axis=1).values[:, None])
        ).mean(axis=1)
        sa, sb = a.std(axis=1), b.std(axis=1)
        daily_corr = cov / (sa * sb).replace(0, np.nan)
        return float(np.nanmean(np.abs(daily_corr)))

    selected = []
    for f in cand:
        if any(
            _avg_corr(factor_panels[f], factor_panels[s]) >= max_corr for s in selected
        ):
            continue
        selected.append(f)
    return selected


# ── 评估（委托 FactorEval）──


def evaluate_composite(
    composite: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    n_quantiles: int = 5,
    min_dates: int = 5,
) -> dict[str, float]:
    """IC/IR/monotonicity/coverage/score"""
    ev = FactorEval()
    ic_series = ev.ic(composite, returns, min_stocks=10).dropna()
    if len(ic_series) < min_dates:
        zero = {
            "ic_mean": 0.0,
            "std_ic": 0.0,
            "ic_ir": 0.0,
            "t_stat": 0.0,
            "p_value": 0.0,
            "pos_ratio": 0.0,
            "n_days": 0,
            "monotonicity": 0.0,
            "coverage": 0.0,
            "score": 0.0,
            "n_dates": 0,
            "n_stocks": 0,
        }
        for q in range(n_quantiles):
            zero[f"Q{q + 1}"] = 0.0
        return zero

    summary = ev.ic_summary(ic_series)
    grp = ev.group_returns(composite, returns, n_groups=n_quantiles)
    q_means = grp.set_index("group")["mean"].reindex(range(n_quantiles)).values
    mono = float((np.diff(q_means) > 0).mean()) if np.all(np.isfinite(q_means)) else 0.0
    cov = float((composite.notna().sum(axis=1) > 0).mean())
    score = (
        abs(summary["mean_ic"]) * 500
        + abs(summary["ir"]) * 100
        + mono * 50
        + summary["pos_pct"] * 50
    )

    out = {
        "ic_mean": float(summary["mean_ic"]),
        "std_ic": float(summary["std_ic"]),
        "ic_ir": float(summary["ir"]),
        "t_stat": float(summary["t_stat"]),
        "p_value": float(summary["p_value"]),
        "pos_ratio": float(summary["pos_pct"]),
        "n_days": int(summary["n_days"]),
        "monotonicity": round(mono, 4),
        "coverage": round(cov, 4),
        "score": round(score, 2),
        "n_dates": len(ic_series),
        "n_stocks": int(composite.shape[1]),
    }
    for q in range(n_quantiles):
        out[f"Q{q + 1}"] = round(
            float(q_means[q]) if np.isfinite(q_means[q]) else 0.0, 6
        )
    return out


# ── 端到端编排（使用 FactorCache）──


def optimize_composite(
    factor_names: list[str],
    base_weights: dict[str, float],
    *,
    start: str,
    end: str,
    strategy: Literal["perturb", "ols", "greedy"] = "perturb",
    train_end: str | None = None,
    gate_factor: str | None = None,
    gated_factors: list[str] | None = None,
    n_iterations: int = 100,
    seed: int | None = None,
) -> dict[str, Any]:
    """端到端优化：加载面板 → 生成变体 → 评估 → 返回最佳"""
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    panels = cache.get_many(factor_names, start, end, ohlcv_fallback=True)
    panels, returns = cache.with_returns(factor_names, start, end, ohlcv_fallback=True)

    all_results: list[dict] = []
    weights_history: list[dict] = []

    def _eval_one(w: dict[str, float]) -> tuple[dict, pd.DataFrame]:
        if gate_factor is not None and gated_factors:
            comp = gated_composite(panels, w, gate_factor, gated_factors)
        else:
            comp = build_composite(panels, w)
        return evaluate_composite(comp, returns), comp

    if strategy == "perturb":
        variants = perturb_weights(base_weights) + perturb_weights_random(
            base_weights, n_iterations, seed=seed
        )
        for w in variants:
            ev, _ = _eval_one(w)
            all_results.append(ev)
            weights_history.append(w)
    elif strategy == "ols":
        train_panels = cache.get_many(
            factor_names, start, train_end or end, ohlcv_fallback=True
        )
        _, train_ret = cache.with_returns(factor_names, start, train_end or end)
        w_ols = ols_ensemble(train_panels, train_ret)
        ev, comp = _eval_one(w_ols)
        all_results.append(ev)
        weights_history.append(w_ols)
    elif strategy == "greedy":
        ic_scores = {}
        for f in factor_names:
            if f in panels:
                ev_f = evaluate_composite(panels[f], returns, min_dates=5)
                ic_scores[f] = ev_f.get("ic_mean", 0.0)
        selected = select_low_correlation(panels, ic_scores)
        w_g = (
            {f: base_weights.get(f, 1.0 / len(selected)) for f in selected}
            if selected
            else base_weights
        )
        ev, comp = _eval_one(w_g)
        all_results.append(ev)
        weights_history.append(w_g)
    else:
        raise ValueError(
            f"strategy must be 'perturb' | 'ols' | 'greedy', got {strategy!r}"
        )

    best_idx = max(range(len(all_results)), key=lambda i: all_results[i]["score"])
    return {
        "best_weights": weights_history[best_idx],
        "best_composite": build_composite(panels, weights_history[best_idx]),
        "best_eval": all_results[best_idx],
        "all_results": all_results,
        "weights_history": weights_history,
    }
