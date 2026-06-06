"""a_plus_grader — A+ 复合判定核心。"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import (
    cross_sectional_ic,
    ic_half_life,
    ic_newey_west_tstat,
)
from analysis_v2.ml.alpha_lab.config import APlusCriteria
from analysis_v2.ml.alpha_lab.grading.anti_overfit_wrap import (
    AntiOverfitSummary,
    run_anti_overfit,
)
from analysis_v2.ml.alpha_lab.grading.grade_thresholds import get_grade
from analysis_v2.ml.alpha_lab.grading.multi_period import (
    PeriodICStats,
    compute_period_stats,
)
from analysis_v2.ml.alpha_lab.grading.pool_grader import (
    PoolScore,
    evaluate_pools,
)

logger = logging.getLogger(__name__)


@dataclass
class APlusScore:
    """alpha_lab 因子评级结果。"""

    name: str
    expression: str
    complexity: int = 0

    total_score: float = 0.0
    grade: str = "D"
    is_a_plus: bool = False
    reasons_pass: list[str] = field(default_factory=list)
    reasons_fail: list[str] = field(default_factory=list)

    period_stats: dict[str, PeriodICStats] = field(default_factory=dict)
    pool_scores: dict[str, PoolScore] = field(default_factory=dict)
    anti_overfit: AntiOverfitSummary | None = None
    ic_half_life: float = 0.0
    nw_t_stat: float = 0.0
    nw_p_value: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.anti_overfit is not None:
            d["anti_overfit"] = self.anti_overfit.to_dict()
        else:
            d["anti_overfit"] = None
        return d


def _build_wide(panel_df: pd.DataFrame, factor_col: str) -> pd.DataFrame:
    if isinstance(panel_df, pd.Series):
        return panel_df.unstack(level=1)
    if factor_col in panel_df.columns:
        return panel_df[factor_col].unstack(level=1)
    if panel_df.shape[1] == 1:
        return panel_df.iloc[:, 0].unstack(level=1)
    return panel_df


def _safe_half_life(factor_wide: pd.DataFrame, returns_wide: pd.DataFrame) -> float:
    try:
        ic_series = cross_sectional_ic(factor_wide, returns_wide).dropna()
        if len(ic_series) < 20:
            return 0.0
        return float(ic_half_life(ic_series))
    except Exception:
        return 0.0


def _safe_nw_tstat(factor_wide: pd.DataFrame, returns_wide: pd.DataFrame) -> tuple[float, float]:
    try:
        ic_series = cross_sectional_ic(factor_wide, returns_wide).dropna()
        if len(ic_series) < 20:
            return 0.0, 1.0
        t_stat = float(ic_newey_west_tstat(ic_series))
        from scipy import stats as sp_stats

        p = float(2 * (1 - sp_stats.t.cdf(abs(t_stat), df=max(len(ic_series) - 1, 1))))
        return t_stat, p
    except Exception:
        return 0.0, 1.0


def _build_pool_view(
    factor_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    pools: list[str],
    panel_for_universe: pd.DataFrame | None,
    min_pool_ir: float,
) -> dict[str, PoolScore]:
    return evaluate_pools(
        factor_wide=factor_wide,
        returns_wide=returns_wide,
        pools=pools,
        panel_for_universe=panel_for_universe,
        min_ir=min_pool_ir,
    )


def _compute_total_score(
    period_stats: dict[str, PeriodICStats],
    pool_scores: dict[str, PoolScore],
    anti_overfit: AntiOverfitSummary,
    ic_half_life: float,
    complexity: int,
    criteria: APlusCriteria,
) -> float:
    """A+ 复合 score 公式（0-100）。"""
    avg_ir = float(np.mean([abs(s.ic_ir) for s in period_stats.values()])) if period_stats else 0.0
    ir_score = min(100.0, avg_ir * 50.0)

    ic_mean_combined = float(np.mean([abs(s.ic_mean) for s in period_stats.values()])) if period_stats else 0.0
    ic_score = min(100.0, ic_mean_combined * 1000.0)

    pos_ratio = float(np.mean([s.ic_pos_ratio for s in period_stats.values()])) if period_stats else 0.0
    pos_score = pos_ratio * 100.0

    half_life_score = min(100.0, ic_half_life * 5.0)

    n_pools_passed = sum(1 for ps in pool_scores.values() if ps.passed)
    pool_score = (n_pools_passed / max(len(pool_scores), 1)) * 100.0

    ao_score = anti_overfit.score

    complexity_penalty = max(0.0, (complexity - 15) * 2.0)

    total = (
        0.20 * ir_score
        + 0.15 * ic_score
        + 0.10 * pos_score
        + 0.10 * half_life_score
        + 0.10 * pool_score
        + 0.35 * ao_score
    ) - complexity_penalty
    return max(0.0, min(100.0, total))


def grade_a_plus(
    name: str,
    expression: str,
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    complexity: int,
    years: tuple[int, ...],
    pools: list[str] | None = None,
    panel_for_universe: pd.DataFrame | None = None,
    criteria: APlusCriteria | None = None,
) -> APlusScore:
    """A+ 复合评级主入口。

    Args:
        name: 因子名
        expression: 因子表达式
        factor_panel: MultiIndex(date, symbol) × 因子列
        returns_panel: MultiIndex(date, symbol) × 1 列 future_return_1d
        complexity: 表达式 token 数
        years: 用于计算各期 IC 的年份列表
        pools: 股票池列表
        panel_for_universe: 用于 universe 推断的面板（需要 market_cap）
        criteria: A+ 判定阈值

    Returns:
        APlusScore 含所有维度结果 + is_a_plus 复合判定
    """
    criteria = criteria or APlusCriteria()
    pools = pools or ["HS300", "ZZ500", "ZZ1000", "ALL"]

    factor_wide = _build_wide(factor_panel, name if name in factor_panel.columns else factor_panel.columns[0])
    returns_wide = _build_wide(returns_panel, "future_return_1d")

    common_dates = factor_wide.index.intersection(returns_wide.index)
    common_syms = factor_wide.columns.intersection(returns_wide.columns)
    factor_wide = factor_wide.loc[common_dates, common_syms]
    returns_wide = returns_wide.loc[common_dates, common_syms]

    if factor_wide.shape[0] < 20:
        return APlusScore(
            name=name,
            expression=expression,
            complexity=complexity,
            grade="D",
            is_a_plus=False,
            reasons_fail=[f"insufficient dates: {factor_wide.shape[0]}"],
        )

    period_stats: dict[str, PeriodICStats] = {}
    for y in years:
        period_stats[str(int(y))] = compute_period_stats(factor_wide, returns_wide, period=str(int(y)))

    pool_scores = _build_pool_view(
        factor_wide=factor_wide,
        returns_wide=returns_wide,
        pools=pools,
        panel_for_universe=panel_for_universe,
        min_pool_ir=criteria.min_pool_ir,
    )

    ao = run_anti_overfit(factor_wide, returns_wide)
    hl = _safe_half_life(factor_wide, returns_wide)
    t_stat, p_val = _safe_nw_tstat(factor_wide, returns_wide)

    total_score = _compute_total_score(
        period_stats=period_stats,
        pool_scores=pool_scores,
        anti_overfit=ao,
        ic_half_life=hl,
        complexity=complexity,
        criteria=criteria,
    )
    grade = get_grade(total_score)

    score_obj = APlusScore(
        name=name,
        expression=expression,
        complexity=complexity,
        total_score=total_score,
        grade=grade,
        period_stats=period_stats,
        pool_scores=pool_scores,
        anti_overfit=ao,
        ic_half_life=hl,
        nw_t_stat=t_stat,
        nw_p_value=p_val,
    )

    reasons_pass: list[str] = []
    reasons_fail: list[str] = []

    if total_score >= criteria.min_total_score:
        reasons_pass.append(f"total_score={total_score:.1f} >= {criteria.min_total_score}")
    else:
        reasons_fail.append(f"total_score={total_score:.1f} < {criteria.min_total_score}")

    year_irs = {y: s.ic_ir for y, s in period_stats.items()}
    if year_irs and all(abs(ir) >= criteria.min_ir_per_year for ir in year_irs.values()):
        reasons_pass.append(f"per-year |IR| >= {criteria.min_ir_per_year} (yrs={list(year_irs.keys())})")
    else:
        weak_years = [y for y, ir in year_irs.items() if abs(ir) < criteria.min_ir_per_year]
        reasons_fail.append(f"weak years: {weak_years} (|IR| < {criteria.min_ir_per_year})")

    if ao.score >= criteria.min_anti_overfit_score:
        reasons_pass.append(f"anti-overfit={ao.score:.0f} (recommendation={ao.recommendation})")
    else:
        reasons_fail.append(
            f"anti-overfit={ao.score:.0f} < {criteria.min_anti_overfit_score} ({ao.passed_count}/4 passed)"
        )

    if hl > criteria.min_ic_half_life:
        reasons_pass.append(f"ic_half_life={hl:.1f} > {criteria.min_ic_half_life}")
    else:
        reasons_fail.append(f"ic_half_life={hl:.1f} <= {criteria.min_ic_half_life}")

    n_pools_passed = sum(1 for ps in pool_scores.values() if ps.passed)
    if n_pools_passed >= criteria.min_pools_passed:
        reasons_pass.append(f"pools_passed={n_pools_passed} >= {criteria.min_pools_passed}")
    else:
        reasons_fail.append(
            f"pools_passed={n_pools_passed} < {criteria.min_pools_passed} (of {len(pool_scores)})"
        )

    if complexity <= criteria.max_complexity:
        reasons_pass.append(f"complexity={complexity} <= {criteria.max_complexity}")
    else:
        reasons_fail.append(f"complexity={complexity} > {criteria.max_complexity}")

    if criteria.require_yearly_no_reversal:
        any_reversal = any(s.n_yearly_reversals > 0 for s in period_stats.values())
        if not any_reversal:
            reasons_pass.append("no yearly sign reversal")
        else:
            reasons_fail.append("yearly sign reversal detected")

    score_obj.reasons_pass = reasons_pass
    score_obj.reasons_fail = reasons_fail
    score_obj.is_a_plus = len(reasons_fail) == 0
    return score_obj


__all__ = ["APlusScore", "grade_a_plus"]
