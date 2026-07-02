"""APlusGradingComponent — wrap alpha_lab A+ grading as a platform Component."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform.protocols.component import ComponentBase, ComponentMeta


class APlusGradingComponent(ComponentBase):
    """Wrap ``analysis_v2.ml.alpha_lab.grading.grade_a_plus`` as a Component.

    Evaluates a single factor expression against the A+ criteria.
    Expects panels ``factor_panel`` and ``returns_panel`` (MultiIndex
    ``(date, symbol)``) in the :class:`~.Context`.

    Parameters
    ----------
    expression : str
        Factor expression to evaluate (e.g. ``"rank(roc(close, 20))"``).
    name : str
        Human-readable factor name (default ``"a_plus_candidate"``).
    panel_name : str
        Context panel key for the factor panel (default ``"factor_panel"``).
    returns_panel_name : str
        Context panel key for the returns panel (default ``"returns_panel"``).
    extra_panel_name : str | None
        Optional extra panel (e.g. close) for expression evaluation.
    years : tuple[int, ...]
        Years to evaluate (default ``(2024, 2025, 2026)``).
    pools : list[str]
        Pool names for cross-pool grading (default
        ``["HS300", "ZZ500", "ZZ1000", "ALL"]``).
    criteria_preset : str
        ``"strict"``, ``"balanced"``, or ``"relaxed"``.
    output_name : str
        Context panel key for the result (default ``"a_plus_grade"``).
    """

    meta = ComponentMeta(
        name="a_plus_grader",
        category="research",
        lifecycle="EXPERIMENTAL",
        description="A+ factor grading (wraps alpha_lab grade_a_plus)",
    )

    def __init__(  # noqa: PLR0913
        self,
        expression: str,
        name: str = "a_plus_candidate",
        panel_name: str = "factor_panel",
        returns_panel_name: str = "returns_panel",
        extra_panel_name: str | None = None,
        years: tuple[int, ...] = (2024, 2025, 2026),
        pools: list[str] | None = None,
        criteria_preset: str = "balanced",
        output_name: str = "a_plus_grade",
    ) -> None:
        self.expression = expression
        self.name = name
        self.panel_name = panel_name
        self.returns_panel_name = returns_panel_name
        self.extra_panel_name = extra_panel_name
        self.years = years
        self.pools = pools or ["HS300", "ZZ500", "ZZ1000", "ALL"]
        self.criteria_preset = criteria_preset
        self.output_name = output_name

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        from analysis_v2.ml.alpha_lab.config import APlusCriteria
        from analysis_v2.ml.alpha_lab.grading import grade_a_plus
        from analysis_v2.ml.alpha_lab.mining.complexity import (
            count_expression_complexity,
        )

        factor_panel = ctx.panel(self.panel_name)
        returns_panel = ctx.panel(self.returns_panel_name)
        extra_panel = ctx.panel(self.extra_panel_name) if self.extra_panel_name else None

        complexity = count_expression_complexity(self.expression)
        criteria = APlusCriteria.from_preset(self.criteria_preset)

        score = grade_a_plus(
            name=self.name,
            expression=self.expression,
            factor_panel=factor_panel,
            returns_panel=returns_panel,
            complexity=complexity,
            years=self.years,
            pools=self.pools,
            panel_for_universe=factor_panel,
            criteria=criteria,
            extra_panel=extra_panel,
        )

        row: dict[str, Any] = {
            "name": self.name,
            "expression": self.expression,
            "total_score": score.total_score,
            "grade": score.grade,
            "is_a_plus": score.is_a_plus,
            "complexity": complexity,
            "n_pools_passed": sum(1 for ps in score.pool_scores.values() if ps.passed),
            "n_periods": len(score.period_stats),
        }
        if score.anti_overfit is not None:
            row["ao_score"] = score.anti_overfit.score
            row["ao_recommendation"] = score.anti_overfit.recommendation
        row["ic_half_life"] = score.ic_half_life
        row["nw_t_stat"] = score.nw_t_stat
        row["nw_p_value"] = score.nw_p_value
        row["reasons_pass"] = "; ".join(score.reasons_pass)
        row["reasons_fail"] = "; ".join(score.reasons_fail)
        row["pool_scores"] = {p: ps.to_dict() for p, ps in score.pool_scores.items()}
        row["period_stats"] = {p: ps.to_dict() for p, ps in score.period_stats.items()}

        return pd.DataFrame([row])


__all__ = ["APlusGradingComponent"]
