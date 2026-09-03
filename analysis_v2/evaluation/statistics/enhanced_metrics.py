"""Enhanced factor evaluation metrics — IC decay curve, Q1/Q5 vol, score, grade, etc."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core import ic_core
from analysis_v2.core.metrics import annualized_vol, max_drawdown, sharpe_ratio
from analysis_v2.core.panel import build_returns_panel
from analysis_v2.data._error import API_EXCEPTIONS

logger = logging.getLogger(__name__)


def compute_enhanced_metrics(
    factor_panels: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
    min_dates: int = 10,
    min_stocks: int = 10,
    quantiles: int = 5,
) -> pd.DataFrame:
    """Compute enhanced evaluation metrics for all factors.

    For each factor panel, computes:
      - IC decay curve (lag 1, 5, 10, 20)
      - Q1/Q5 annualized volatility
      - Monotonicity (fraction of monotonic quantile returns)
      - Turnover (Q5 membership change)
      - Coverage (fraction of non-NaN entries)
      - Composite score (0-100) + letter grade (A/B/C/D)

    Args:
        factor_panels: {name: date x symbol DataFrame}
        close_panel: date x symbol close prices
        min_dates: minimum common dates required
        min_stocks: minimum stocks per date required
        quantiles: number of quantile buckets

    Returns:
        DataFrame sorted by total_score descending, with columns:
        factor, ic_mean, ic_std, ic_ir, ic_pos_ratio, ic_pvalue,
        ic_half_life, ic_decay, ic_lag1/5/10/20,
        q1_ret, q5_ret, spread_ret, ann_spread, monotonicity,
        ls_sharpe, ls_max_dd, q1_vol, q5_vol,
        roll_ic_mean, roll_ic_std, turnover, coverage,
        total_score, grade
    """
    results: list[dict[str, Any]] = []

    for fname, fp in factor_panels.items():
        try:
            r = _evaluate_single(
                fname, fp, close_panel, min_dates, min_stocks, quantiles
            )
            if r:
                results.append(r)
        except API_EXCEPTIONS:
            continue

    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)
    if "total_score" in df.columns:
        df = df.sort_values("total_score", ascending=False).reset_index(drop=True)
    return df


def _align_panels(
    fp: pd.DataFrame,
    cp: pd.DataFrame,
    min_dates: int,
    min_stocks: int,
) -> tuple[pd.DataFrame, pd.DataFrame] | tuple[None, None]:
    """Align factor and close panels on common dates and stocks."""
    common_stocks = fp.columns.intersection(cp.columns)
    if len(common_stocks) == 0:
        return None, None

    common_dates = fp.index.intersection(cp.index)
    if len(common_dates) < min_dates:
        return None, None

    fp = fp.loc[common_dates, common_stocks]
    cp = cp.loc[common_dates, common_stocks]
    fp = fp.dropna(how="all", axis=0).dropna(how="all", axis=1)
    if fp.shape[0] < min_dates or fp.shape[1] < min_stocks:
        return None, None
    cp = cp.loc[fp.index, fp.columns]
    return fp, cp


def _evaluate_single(
    fname: str,
    fp: pd.DataFrame,
    close_panel: pd.DataFrame,
    min_dates: int,
    min_stocks: int,
    quantiles: int,
) -> dict[str, Any] | None:
    """Evaluate a single factor with all enhanced metrics."""
    fp_aligned, cp_aligned = _align_panels(fp, close_panel, min_dates, min_stocks)
    if fp_aligned is None:
        return None

    n_dates = len(fp_aligned)
    n_stocks_avg = int(fp_aligned.notna().sum(axis=1).mean())

    # Forward returns — build_returns_panel gives the correct N-day
    # *cumulative* forward return (close.shift(-p) / close - 1) for every
    # lag in one pass. A prior version computed the multi-lag IC decay
    # curve via `pct_change().shift(-lag)`, which for lag > 1 is the
    # *single-day* return occurring `lag` days later, not the `lag`-day
    # holding return the ic_decay_lags[] curve is supposed to measure — only
    # lag=1 happened to be correct. See tests/evaluation/test_ic_decay_lags.py.
    returns_panel = build_returns_panel(cp_aligned, periods=[1, 5, 10, 20])
    returns = returns_panel[1].dropna(how="all")

    # ── IC analysis ──
    rank_ic = ic_core.cross_sectional_ic(fp_aligned, returns)
    valid_ic = rank_ic.dropna()
    if len(valid_ic) < 5:
        return None

    ic_mean_val = ic_core.ic_mean(valid_ic)
    ic_std_val = ic_core.ic_std(valid_ic)
    ic_ir_val = ic_core.ic_ir(valid_ic)
    ic_pos_ratio = ic_core.ic_positive_ratio(valid_ic)
    ic_decay_val = ic_core.ic_decay(valid_ic)
    ic_half_life_val = ic_core.ic_half_life(valid_ic)
    p_val = ic_core.ic_significance(valid_ic)

    # ── IC decay multi-lag (cumulative N-day forward return per lag) ──
    ic_decay_lags: dict[int, float] = {}
    for lag in [1, 5, 10, 20]:
        lag_ic = ic_core.cross_sectional_ic(fp_aligned, returns_panel[lag])
        valid_lag = lag_ic.dropna()
        ic_decay_lags[lag] = float(valid_lag.mean()) if len(valid_lag) >= 5 else 0.0

    # ── Quantile returns ──
    common_dates = fp_aligned.index.intersection(returns.index)
    n_group_dates = len(common_dates)
    q_returns = np.full((n_group_dates, quantiles), np.nan)
    q1_daily = np.full(n_group_dates, np.nan)
    q5_daily = np.full(n_group_dates, np.nan)

    for idx, date in enumerate(common_dates):
        fv = fp_aligned.loc[date].dropna()
        rv = returns.loc[date].reindex(fv.index).dropna()
        common = fv.index.intersection(rv.index)
        fv, rv = fv[common], rv[common]
        if len(fv) < quantiles:
            continue
        pct = fv.rank(pct=True)
        q = (pct * quantiles).clip(0, quantiles - 1e-10).astype(int)
        for j in range(quantiles):
            mask = q == j
            if mask.sum() > 0:
                q_returns[idx, j] = rv[mask].mean()
        q1_mask, q5_mask = q == 0, q == (quantiles - 1)
        q1_daily[idx] = rv[q1_mask].mean() if q1_mask.sum() > 0 else np.nan
        q5_daily[idx] = rv[q5_mask].mean() if q5_mask.sum() > 0 else np.nan

    mean_returns = np.nanmean(q_returns, axis=0)
    if len(mean_returns) < quantiles or np.any(np.isnan(mean_returns)):
        return None

    q1_ret, q5_ret = float(mean_returns[0]), float(mean_returns[-1])
    spread_ret = q5_ret - q1_ret
    ann_spread = spread_ret * np.sqrt(252)

    # Long-short Sharpe, max drawdown, Q1/Q5 vol
    spread_daily = q5_daily - q1_daily
    valid_spread = spread_daily[~np.isnan(spread_daily)]
    if len(valid_spread) > 5:
        ls_sharpe = sharpe_ratio(pd.Series(valid_spread), 252)
        ls_max_dd = max_drawdown(pd.Series(valid_spread), method="arithmetic")
        q1_valid = q1_daily[~np.isnan(q1_daily)]
        q5_valid = q5_daily[~np.isnan(q5_daily)]
        q1_vol = annualized_vol(pd.Series(q1_valid), 252) if len(q1_valid) > 5 else 0.0
        q5_vol = annualized_vol(pd.Series(q5_valid), 252) if len(q5_valid) > 5 else 0.0
    else:
        ls_sharpe = ls_max_dd = q1_vol = q5_vol = 0.0

    # Monotonicity
    diffs = np.diff(mean_returns)
    monotonicity = float(np.mean(diffs > 0))

    # Rolling IC
    window = min(60, len(valid_ic))
    n = len(valid_ic)
    roll_vals = [valid_ic.iloc[i - window : i].mean() for i in range(window, n + 1)]
    roll_ic_mean = float(np.mean(roll_vals)) if roll_vals else 0.0
    roll_ic_std = float(np.std(roll_vals)) if roll_vals else 0.0

    # Turnover
    prev_q5 = None
    turnovers: list[float] = []
    for date in common_dates:
        fv = fp_aligned.loc[date].dropna()
        if len(fv) < quantiles:
            continue
        pct = fv.rank(pct=True)
        q = (pct * quantiles).clip(0, quantiles - 1e-10).astype(int)
        cur_top = set(fv.index[q == (quantiles - 1)])
        if prev_q5 is not None and len(prev_q5) > 0 and len(cur_top) > 0:
            overlap = len(cur_top & prev_q5) / len(prev_q5)
            turnovers.append(1 - overlap)
        prev_q5 = cur_top
    turnover = float(np.mean(turnovers)) if turnovers else 0.0

    # Coverage
    coverage = float(fp_aligned.notna().sum().sum() / fp_aligned.size)

    # Composite score —— 独立于 evaluation.statistics.scoring.FactorScorer
    # （UnifiedEvaluator 证书上实际展示的评级来源）的另一套公式：这里没有
    # QualityGateResult 可用（compute_enhanced_metrics 是给
    # api.evaluate_factors() 之类快速批量指标扫描用的轻量路径，不跑完整
    # Gate 流程），权重和分档（4 档 A-D vs FactorScorer 的 9 档 A+-D）也不
    # 同。统一口径需要研究口径拍板，不是可单方面判定对错的代码 bug，故
    # 未合并——调用方不应把这里的 grade 当成和 UnifiedEvaluator 证书等价
    # 的权威评级。
    score = 0.0
    score += min(25, max(0, ic_mean_val * 500))
    score += min(25, max(0, ic_ir_val * 25))
    score += min(25, max(0, ann_spread * 200))
    score += min(25, max(0, monotonicity * 25))
    grade = "A" if score >= 80 else "B" if score >= 60 else "C" if score >= 40 else "D"

    return {
        "factor": fname,
        "n_dates": n_dates,
        "n_stocks_avg": n_stocks_avg,
        "ic_mean": round(ic_mean_val, 6),
        "ic_std": round(ic_std_val, 6),
        "ic_ir": round(ic_ir_val, 4),
        "ic_pos_ratio": round(ic_pos_ratio, 4),
        "ic_pvalue": round(float(p_val), 4),
        "ic_half_life": round(ic_half_life_val, 2),
        "ic_decay": round(ic_decay_val, 4),
        "ic_lag1": round(ic_decay_lags[1], 6),
        "ic_lag5": round(ic_decay_lags[5], 6),
        "ic_lag10": round(ic_decay_lags[10], 6),
        "ic_lag20": round(ic_decay_lags[20], 6),
        "q1_ret": round(q1_ret, 6),
        "q5_ret": round(q5_ret, 6),
        "spread_ret": round(spread_ret, 6),
        "ann_spread": round(ann_spread, 4),
        "monotonicity": round(monotonicity, 4),
        "ls_sharpe": round(ls_sharpe, 4),
        "ls_max_dd": round(ls_max_dd, 6),
        "q1_vol": round(q1_vol, 4),
        "q5_vol": round(q5_vol, 4),
        "roll_ic_mean": round(roll_ic_mean, 6),
        "roll_ic_std": round(roll_ic_std, 6),
        "turnover": round(turnover, 4),
        "coverage": round(coverage, 4),
        "total_score": round(score, 2),
        "grade": grade,
    }
