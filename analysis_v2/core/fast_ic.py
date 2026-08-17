"""Fast pre-screen / sampling path for the main evaluation pipeline.

Role: quickly compute IC across a large factor pool to surface candidates,
then route promising factors to UnifiedEvaluator for full Gate-based evaluation.

IC implementation sourced from analysis_v2.core.ic_core (single source of truth).
Full evaluation entry: analysis_v2.evaluation.reporting.unified.UnifiedEvaluator
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from analysis_v2.core import ic_core
from analysis_v2.core.metrics import annualized_return, max_drawdown

logger = logging.getLogger("factor_pool")


def _vectorized_rank_ic(
    factor: pd.DataFrame, returns: pd.DataFrame, min_stocks: int
) -> pd.Series:
    """Cross-sectional Spearman IC per date, vectorized across all dates.

    Numerically equivalent to ``ic_core.cross_sectional_ic(factor, returns,
    method="rank", min_stocks=min_stocks)`` (same rank-average tie-breaking,
    same NaN/min_stocks handling) but avoids the per-date Python loop over
    ``scipy.stats.spearmanr`` — that loop is the dominant cost of batch
    screening hundreds of factors (see tests/api/test_api_contract.py::
    test_screen_factors_throughput_benchmark, which this function exists to
    satisfy). Kept local to this fast-path module rather than replacing
    ic_core.cross_sectional_ic itself, to avoid any risk of numerical
    drift in the many other call sites that depend on the canonical
    (slower, scipy-based) implementation.

    Args:
        factor, returns: date x symbol panels, already aligned on the same
            index and columns (caller's responsibility, matching how this
            is invoked inside fast_ic_eval).
        min_stocks: dates with fewer than this many jointly-valid
            (non-NaN in both panels) stocks are set to NaN.

    Returns:
        Series indexed by date (NaN dropped is NOT done here — caller
        drops as needed, matching cross_sectional_ic's contract of
        returning NaN rather than omitting under-covered dates).
    """
    valid = factor.notna() & returns.notna()
    n_valid = valid.sum(axis=1)

    f_rank = factor.where(valid).rank(axis=1)
    r_rank = returns.where(valid).rank(axis=1)

    f_centered = f_rank.sub(f_rank.mean(axis=1), axis=0)
    r_centered = r_rank.sub(r_rank.mean(axis=1), axis=0)

    numerator = (f_centered * r_centered).sum(axis=1)
    denom = np.sqrt((f_centered**2).sum(axis=1) * (r_centered**2).sum(axis=1))

    with np.errstate(invalid="ignore", divide="ignore"):
        ic = numerator / denom
    ic = ic.where(denom > 1e-15)
    return ic.where(n_valid >= min_stocks)


def fast_ic_eval(
    panels: dict[str, pd.DataFrame],
    rets: pd.DataFrame,
    min_dates: int = 20,
    min_stocks: int = 50,
) -> pd.DataFrame:
    """Batch IC evaluation across factor panels.

    For each factor panel computes: IC mean/std/IR, positive ratio, p-value,
    IC decay, spread return, turnover, and a composite score.

    Args:
        panels: {factor_name: date x symbol DataFrame}
        rets: Forward-return panel (date x symbol)
        min_dates: Minimum valid dates required
        min_stocks: Minimum stocks required

    Returns:
        DataFrame with one row per factor, sorted by score descending
    """
    t0 = time.time()
    records = []
    names = sorted(panels.keys())

    for idx, name in enumerate(names):
        fp = panels[name]
        if not isinstance(fp, (pd.DataFrame, pd.Series)):
            continue
        if isinstance(fp, pd.Series):
            fp = fp.to_frame(name)
        common_d = fp.index.intersection(rets.index)
        common_s = fp.columns.intersection(rets.columns)
        if len(common_d) < min_dates or len(common_s) < min_stocks:
            continue
        f = fp.loc[common_d, common_s]
        r = rets.loc[common_d, common_s]

        if f.isna().all().all():
            continue
        if f.notna().sum().sum() < min_stocks:
            continue

        # is_market_level 判断: 仅对"足够非空"的行计算 std/abs_mean,
        # 否则会因稀疏因子多数行全 NaN (per_row_std/mean 都 NaN, fillna(0)=0)
        # 把中位数塌到 0, 误触 market_level 分支并用市场级 60d rolling IC
        # 替代截面 IC — 截面信息被完全丢失。
        # 修复: 只取 n_valid_per_row >= max(min_stocks, 2) 的行参与中位数判断,
        # 当有效行数 < 30 时直接否定 market_level (避免 fallback 误算),
        # 因为真正截面级别的因子也应有足够多非空行支持判断。
        n_valid_per_row = f.notna().sum(axis=1)
        eligible_rows = n_valid_per_row[n_valid_per_row >= max(min_stocks, 2)]
        is_market_level = False
        if len(eligible_rows) >= 30:
            std_eligible = f.std(axis=1).loc[eligible_rows.index]
            mean_eligible = (
                f.abs().mean(axis=1).replace(0, np.nan).loc[eligible_rows.index]
            )
            ratio = (std_eligible / mean_eligible).dropna()
            if len(ratio) >= 30:
                is_market_level = bool(ratio.median() < 1e-6)

        if is_market_level:
            f_daily = f.mean(axis=1)
            market_ret = r.mean(axis=1)
            f_daily, market_ret = f_daily.align(market_ret, join="inner")
            valid = f_daily.notna() & market_ret.notna()
            f_daily = f_daily[valid]
            market_ret = market_ret[valid]
            if len(f_daily) < 60:
                continue
            win = 60
            rank_ic = pd.Series(
                [
                    f_daily.iloc[i - win : i]
                    .rank()
                    .corr(market_ret.iloc[i - win : i].rank())
                    for i in range(win, len(f_daily) + 1)
                ],
                index=f_daily.index[win - 1 :],
            )
            rank_ic = rank_ic.dropna()
        else:
            rank_ic = _vectorized_rank_ic(f, r, min_stocks=min_stocks).dropna()

        if len(rank_ic) < min_dates:
            continue

        ic_mean = ic_core.ic_mean(rank_ic)
        ic_std = ic_core.ic_std(rank_ic)
        ic_ir = ic_core.ic_ir(rank_ic)
        ic_pos = ic_core.ic_positive_ratio(rank_ic)
        # Bug C1: ic_core.ic_significance 返回真 t-stat (mean/std*sqrt(N))，
        # 与 facade.ic_summary 的 "t_stat" 一致，不是 IR。P1 csv 输出真 t_stat
        # 让 P2 fallback 与 P2 主路径用同一定义。
        ic_t_stat, ic_pval = ic_core.ic_significance(  # type: ignore[misc]
            rank_ic, return_t_stat=True
        )
        ic_decay = ic_core.ic_decay(rank_ic)

        grp_means: list[float] = [np.nan] * 5
        try:
            q = f.rank(axis=1, pct=True)
            q1_mask = q.apply(lambda x: x <= 0.2).astype(float).replace(0, np.nan)
            q5_mask = q.apply(lambda x: x > 0.8).astype(float).replace(0, np.nan)
            q1_ret = (r * q1_mask).sum(axis=1) / q1_mask.sum(axis=1)
            q5_ret = (r * q5_mask).sum(axis=1) / q5_mask.sum(axis=1)
            # 5 分位分组收益（向量化）：复用同一 pct rank 矩阵，
            # 让 full_eval 的 grp_* 列有真实数据而非占位 NaN
            for k in range(5):
                lo, hi = k / 5.0, (k + 1) / 5.0
                g_mask = ((q > lo) & (q <= hi)).astype(float).replace(0, np.nan)
                g_ret = (r * g_mask).sum(axis=1) / g_mask.sum(axis=1)
                grp_means[k] = float(g_ret.mean())
            spread = (q5_ret - q1_ret).dropna()
            if len(spread) == 0:
                spr_mean = 0.0
                spr_ann = 0.0
                spr_t = 0.0
                max_dd = 0.0
                msg = "empty spread"
                raise ValueError(msg)
            spr_mean = float(spread.mean())
            spr_ann = annualized_return(spread, 252)
            spr_t = (
                float(spread.mean() / (spread.std(ddof=1) / np.sqrt(len(spread))))
                if len(spread) > 1 and spread.std() > 1e-10
                else 0.0
            )
            max_dd = max_drawdown(spread)
        except Exception:
            spr_mean = spr_ann = spr_t = max_dd = 0.0

        roll_ic_std = (
            float(rank_ic.rolling(60).std().mean())
            if len(rank_ic) >= 60
            else float(rank_ic.std())
        )

        pos_mean = f.abs().mean(axis=1).mean()
        turnover = (
            float(f.diff().abs().mean(axis=1).mean() / pos_mean)
            if pos_mean > 1e-10
            else 0.0
        )

        _spr = 0.0 if np.isnan(spr_mean) else abs(spr_mean) * 10000 * 0.20
        _ic = 0.0 if np.isnan(ic_mean) else abs(ic_mean) * 200 * 0.35
        _ir = 0.0 if np.isnan(ic_ir) else abs(ic_ir) / 0.3 * 100 * 0.30
        _ri = 0.0 if np.isnan(roll_ic_std) else max(0, 100 - roll_ic_std * 200) * 0.15
        # Bug B2/C2: sample-size 惩罚 — n_dates 太小不可信
        # (n - 30) / 120 让 n=150 才到 1.0, n=30 才不为 0, 60 也只有 0.25
        # 防止短期因子 (n=10~30 偶然高 IC/IR) 拿满分挤掉长期稳定因子
        _sample = max(0.0, min(1.0, (len(rank_ic) - 30) / 120.0))
        score = min(100, max(0, (_ic + _ir + _spr + _ri) * _sample))

        records.append(
            {
                "factor": name,
                "n_dates": len(rank_ic),
                "n_stocks": f.shape[1],
                "ic_mean": ic_mean,
                "ic_std": ic_std,
                "ic_ir": ic_ir,
                "p1_ic_ir": ic_ir,
                "ic_t_stat": float(ic_t_stat),
                "ic_pos_ratio": ic_pos,
                "ic_pvalue": round(ic_pval, 6),
                "ic_decay": ic_decay,
                "spread_return": spr_mean,
                "annualized_spread": spr_ann,
                "spread_t_stat": spr_t,
                "max_drawdown": max_dd,
                "turnover": turnover,
                "grp_n_groups": 5,
                "grp_bottom_mean": grp_means[0],
                "grp_top_mean": grp_means[-1],
                "grp_top_minus_bottom": (
                    grp_means[-1] - grp_means[0]
                    if not (np.isnan(grp_means[-1]) or np.isnan(grp_means[0]))
                    else np.nan
                ),
                "grp_monotonic": (
                    bool(
                        all(grp_means[i] < grp_means[i + 1] for i in range(4))
                        or all(grp_means[i] > grp_means[i + 1] for i in range(4))
                    )
                    if not any(np.isnan(m) for m in grp_means)
                    else False
                ),
                "score": score,
            }
        )

        if (idx + 1) % 50 == 0:
            logger.info(
                f"  [{idx + 1}/{len(names)}] {name}: IC={ic_mean:.4f} IR={ic_ir:.4f} ({time.time() - t0:.0f}s)"
            )

    df = pd.DataFrame(records)
    if len(df) > 0:
        df = df.sort_values("score", ascending=False).reset_index(drop=True)
    logger.info(f"Evaluated {len(df)} factors ({time.time() - t0:.1f}s total)")
    return df
