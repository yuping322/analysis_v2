"""full_evaluator — alpha_lab 因子评估器。"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import (
    cross_sectional_ic,
    ic_half_life,
    ic_ir,
    ic_mean,
    ic_positive_ratio,
    ic_std,
)
from analysis_v2.ml.platform.evaluators.anti_overfit_wrap import run_anti_overfit

logger = logging.getLogger(__name__)


@dataclass
class FactorEvalResult:
    """单因子评估结果(精简版)。

    字段含义说明:
      - ``regime_spread``: 高/低 IC 日的 market-wide 平均收益差(IC regime 指标),
        **不是** quintile spread。quintile spread 指标请使用 ``annualized_spread``。
      - ``annualized_spread``: 因子 quintile 1 vs quintile 5 的日均收益差 × 252(年化)。
    """

    name: str
    expression: str
    n_dates: int
    complexity: int = 0
    ic_mean: float = 0.0
    ic_std: float = 0.0
    ic_ir: float = 0.0
    ic_pos_ratio: float = 0.0
    ic_half_life: float = 0.0
    yearly_means: dict[str, float] = field(default_factory=dict)
    n_yearly_reversals: int = 0
    regime_spread: float = 0.0
    annualized_spread: float = 0.0
    max_drawdown: float = 0.0
    monotonicity: float = 0.0
    coverage: float = 0.0
    anti_overfit_score: float = 0.0
    anti_overfit_recommendation: str = ""
    total_score: float = 0.0
    grade: str = "D"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _yearly_means(ic_series: pd.Series) -> tuple[dict[str, float], int]:
    if ic_series.empty:
        return {}, 0
    yearly: dict[str, float] = {}
    for y in sorted(ic_series.index.year.unique()):
        ydata = ic_series[ic_series.index.year == y]
        if len(ydata):
            yearly[str(int(y))] = float(ydata.mean())
    signs = [np.sign(v) for v in yearly.values() if v != 0]
    n_reversals = 0
    if signs:
        main_sign = signs[0]
        n_reversals = sum(1 for s in signs if s != main_sign)
    return yearly, n_reversals


def _compute_quintile_spread(
    factor_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    n_quantiles: int = 5,
) -> tuple[float, float, float, float]:
    """计算 quintile spread (q_top - q_bottom) 与单调性。"""
    common_dates = factor_wide.index.intersection(returns_wide.index)
    if len(common_dates) == 0:
        return 0.0, 0.0, 0.0, 0.0
    f_w = factor_wide.loc[common_dates]
    r_w = returns_wide.loc[common_dates]

    q_returns: list[float] = []
    monos: list[float] = []
    coverage_vals: list[float] = []
    for date in common_dates:
        f = f_w.loc[date].dropna()
        r = r_w.loc[date].reindex(f.index).dropna()
        if len(f) < n_quantiles * 5:
            continue
        try:
            q = pd.qcut(f, n_quantiles, labels=False, duplicates="drop")
        except ValueError:
            continue
        df = pd.DataFrame({"q": q, "r": r}).dropna()
        if df.empty:
            continue
        grp_means = df.groupby("q")["r"].mean()
        if len(grp_means) < 2:
            continue
        q_returns.append(grp_means.iloc[-1] - grp_means.iloc[0])
        coverage_vals.append(len(df) / len(f_w.loc[date].dropna()))
        if len(grp_means) >= 2:
            x = np.arange(len(grp_means))
            y = grp_means.values
            if np.std(x) > 0 and np.std(y) > 0:
                corr = float(np.corrcoef(x, y)[0, 1])
                monos.append(corr)

    if not q_returns:
        return 0.0, 0.0, 0.0, 0.0
    mean_spread = float(np.mean(q_returns))
    std_spread = float(np.std(q_returns))
    ann_spread = mean_spread * 252
    mono = float(np.mean(monos)) if monos else 0.0
    coverage = float(np.mean(coverage_vals)) if coverage_vals else 0.0
    return mean_spread, ann_spread, mono, coverage


def _max_drawdown(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    cum = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    return float(dd.min())


def cross_sectional_ic_safe(
    factor_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
) -> pd.Series:
    """Safe wrapper around cross_sectional_ic for Layer 1 consumption.

    Uses a local import to keep the Layer 1→Layer 0 dependency explicit.
    Component code (Layer 2) should call this instead of core.ic_core directly.
    """
    from analysis_v2.core.ic_core import cross_sectional_ic as _cross_sectional_ic
    return _cross_sectional_ic(factor_wide, returns_wide)




def evaluate_factor(
    name: str,
    expression: str,
    factor_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    complexity: int = 0,
) -> FactorEvalResult:
    """评估单个因子的全套指标。

    Args:
        name: 因子名
        expression: 表达式
        factor_wide: (date × symbol) 因子宽面板
        returns_wide: (date × symbol) 收益宽面板
        complexity: 表达式 token 数

    Returns:
        FactorEvalResult
    """
    try:
        common_dates = factor_wide.index.intersection(returns_wide.index)
        common_syms = factor_wide.columns.intersection(returns_wide.columns)
        if len(common_dates) < 20 or len(common_syms) < 30:
            return FactorEvalResult(
                name=name,
                expression=expression,
                complexity=complexity,
                n_dates=len(common_dates),
                grade="D",
                error=f"insufficient data: {len(common_dates)} dates, {len(common_syms)} syms",
            )

        f_w = factor_wide.loc[common_dates, common_syms]
        r_w = returns_wide.loc[common_dates, common_syms]

        ic_series = cross_sectional_ic(f_w, r_w).dropna()
        if len(ic_series) < 20:
            return FactorEvalResult(
                name=name,
                expression=expression,
                complexity=complexity,
                n_dates=len(ic_series),
                grade="D",
                error="insufficient IC series",
            )

        ic_m = float(ic_mean(ic_series))
        ic_s = float(ic_std(ic_series))
        ir = float(ic_ir(ic_series)) if ic_s > 0 else 0.0
        pos = float(ic_positive_ratio(ic_series))
        hl = float(ic_half_life(ic_series))
        yearly, n_rev = _yearly_means(ic_series)
        spread, ann_spread, mono, coverage = _compute_quintile_spread(f_w, r_w)

        ao = run_anti_overfit(f_w, r_w)

        top5_returns = ic_series[ic_series > ic_series.quantile(0.8)].index
        bot5_returns = ic_series[ic_series < ic_series.quantile(0.2)].index
        if len(top5_returns) > 0 and len(bot5_returns) > 0:
            t5 = float(r_w.loc[top5_returns].mean().mean())
            b5 = float(r_w.loc[bot5_returns].mean().mean())
        else:
            t5 = b5 = 0.0

        regime_spread = t5 - b5  # 高/低 IC 日的 market-wide 平均收益差,非 quintile spread

        ic_total = (
            0.30 * min(100.0, abs(ir) * 50.0)
            + 0.25 * min(100.0, abs(ic_m) * 1000.0)
            + 0.15 * pos * 100
            + 0.10 * min(100.0, hl * 5.0)
            + 0.05 * (coverage * 100.0)
            + 0.15 * (ao.score)
        )
        ic_total -= max(0.0, (complexity - 15) * 2.0)
        ic_total = max(0.0, min(100.0, ic_total))

        from analysis_v2.ml.platform.evaluators.grade_thresholds import get_grade

        return FactorEvalResult(
            name=name,
            expression=expression,
            complexity=complexity,
            n_dates=len(ic_series),
            ic_mean=ic_m,
            ic_std=ic_s,
            ic_ir=ir,
            ic_pos_ratio=pos,
            ic_half_life=hl,
            yearly_means=yearly,
            n_yearly_reversals=n_rev,
            regime_spread=regime_spread,
            annualized_spread=ann_spread,
            monotonicity=mono,
            coverage=coverage,
            anti_overfit_score=ao.score,
            anti_overfit_recommendation=ao.recommendation,
            total_score=ic_total,
            grade=get_grade(ic_total),
        )
    except Exception as e:
        logger.exception("evaluate_factor %s failed: %s", name, e)
        return FactorEvalResult(
            name=name,
            expression=expression,
            complexity=complexity,
            n_dates=0,
            grade="D",
            error=str(e),
        )


__all__ = ["FactorEvalResult", "evaluate_factor"]
