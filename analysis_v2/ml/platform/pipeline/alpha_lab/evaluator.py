"""FactorEvaluatorComponent — 候选因子评估 Component。

对 GA 产生的候选因子计算 IC/IR/过拟合等指标。
依赖面板: ga_candidates, factor_panel, returns_panel, close_panel (可选)
产出面板: evaluation (评估结果表)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic, ic_half_life
from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.evaluators.anti_overfit_wrap import run_anti_overfit
from analysis_v2.ml.platform.evaluators.multi_period import compute_period_stats
from analysis_v2.ml.platform.primitives.expression import safe_eval_factor
from analysis_v2.ml.platform.primitives.expression_utils import (
    count_expression_complexity,
)

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


def _dedup_by_ic(
    candidates: list[dict[str, Any]],
    ic_series_dict: dict[str, pd.Series],
    threshold: float = 0.7,
) -> list[dict[str, Any]]:
    """按 IC 序列相关性去重，优先保留 fitness 高的。"""
    if not candidates or len(candidates) <= 1:
        return list(candidates)

    sorted_f = sorted(candidates, key=lambda x: -float(x.get("fitness", 0.0)))
    selected: list[dict[str, Any]] = []
    selected_ics: list[pd.Series] = []

    for f in sorted_f:
        expr = f.get("expression", "")
        if not expr or expr not in ic_series_dict:
            if expr:
                selected.append(f)
            continue
        cur = ic_series_dict[expr]
        dup = False
        for prev in selected_ics:
            common = cur.index.intersection(prev.index)
            if len(common) < 20:
                continue
            try:
                corr = float(cur.loc[common].corr(prev.loc[common]))
            except Exception:
                continue
            if abs(corr) > threshold:
                dup = True
                break
        if not dup:
            selected.append(f)
            selected_ics.append(cur)
    return selected


class FactorEvaluatorComponent(ComponentBase):
    """对候选因子计算 IC/IR/过拟合等评估指标并去重。"""

    meta = ComponentMeta(
        name="factor_evaluator",
        category="evaluation",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel", "ga_candidates"),
        description="Evaluate GA candidate factors (IC/IR/AO)",
    )

    def __init__(self, corr_threshold: float = 0.7):
        self.corr_threshold = corr_threshold

    def __call__(self, ctx: Context) -> pd.DataFrame:
        candidates_df = ctx.panel("ga_candidates")
        fp = ctx.panel("factor_panel")
        rp = ctx.panel("returns_panel")
        cp = ctx.panel("close_panel") if ctx.has_panel("close_panel") else None

        candidates = candidates_df.to_dict(orient="records")

        # Step 1: 计算 IC 序列用于去重
        r_wide = rp["future_return_1d"].unstack(level=1)
        ic_series_dict: dict[str, pd.Series] = {}
        for c in candidates:
            expr = c.get("expression", "")
            if not expr:
                continue
            try:
                f_w = safe_eval_factor(expr, fp, extra_panel=cp)
                if f_w is None:
                    continue
                common = f_w.index.intersection(r_wide.index)
                common_syms = f_w.columns.intersection(r_wide.columns)
                ic = cross_sectional_ic(
                    f_w.loc[common, common_syms],
                    r_wide.loc[common, common_syms],
                ).dropna()
                if len(ic) > 20:
                    ic_series_dict[expr] = ic
            except Exception:
                continue

        # Step 2: IC 去重
        deduped = _dedup_by_ic(
            candidates, ic_series_dict, threshold=self.corr_threshold
        )
        logger.info("After dedup: %d / %d candidates", len(deduped), len(candidates))

        # Step 3: 对去重后候选计算详细评估指标
        results = []
        for c in deduped:
            expr = c.get("expression", "")
            if not expr:
                continue

            f_w = safe_eval_factor(expr, fp, extra_panel=cp)
            if f_w is None:
                continue

            common = f_w.index.intersection(r_wide.index)
            common_syms = f_w.columns.intersection(r_wide.columns)
            f_w_aligned = f_w.loc[common, common_syms]
            r_w_aligned = r_wide.loc[common, common_syms]

            ic_series = cross_sectional_ic(f_w_aligned, r_w_aligned).dropna()
            if len(ic_series) < 20:
                continue

            period = compute_period_stats(f_w_aligned, r_w_aligned, "all")
            ao = run_anti_overfit(f_w_aligned, r_w_aligned)

            results.append(
                {
                    "expression": expr,
                    "fitness": c.get("fitness", 0.0),
                    "ga_rank": c.get("rank", 0),
                    "ic_mean": period.ic_mean,
                    "ic_ir": period.ic_ir,
                    "ic_half_life": float(ic_half_life(ic_series)),
                    "anti_overfit_score": ao.score,
                    "anti_overfit_rec": ao.recommendation,
                    "complexity": count_expression_complexity(expr),
                }
            )

        logger.info("Evaluated %d candidates", len(results))
        return pd.DataFrame(results)
