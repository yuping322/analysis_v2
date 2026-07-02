"""WalkForwardComponent — wrap alpha_lab walk-forward eval as a platform Component."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform.protocols.component import ComponentBase, ComponentMeta


class WalkForwardComponent(ComponentBase):
    """Run walk-forward validation on a single factor expression.

    Wraps ``analysis_v2.ml.alpha_lab.evaluation.walk_forward.walk_forward_eval``
    as a :class:`~.Component`.  Expects panels ``factor_wide`` and
    ``returns_wide`` (both ``(date, symbol)`` wide DataFrames) in the
    :class:`~.Context`.

    Parameters
    ----------
    name : str
        Factor name.
    expression : str
        Factor expression (informational; not re-evaluated).
    factor_panel_name : str
        Context panel key for the wide factor panel (default ``"factor_wide"``).
    returns_panel_name : str
        Context panel key for the wide returns panel (default
        ``"returns_wide"``).
    n_splits : int
    train_years : float
    val_years : float
    min_ic_ir : float
    consistency_threshold : float
    output_name : str
        Context panel key for the result (default ``"walk_forward"``).
    """

    meta = ComponentMeta(
        name="walk_forward",
        category="research",
        lifecycle="EXPERIMENTAL",
        description="Walk-forward validation (wraps alpha_lab walk_forward_eval)",
    )

    def __init__(  # noqa: PLR0913
        self,
        name: str = "wf_candidate",
        expression: str = "",
        factor_panel_name: str = "factor_wide",
        returns_panel_name: str = "returns_wide",
        n_splits: int = 3,
        train_years: float = 1.0,
        val_years: float = 0.5,
        min_ic_ir: float = 0.3,
        consistency_threshold: float = 0.5,
        output_name: str = "walk_forward",
    ) -> None:
        self.name = name
        self.expression = expression
        self.factor_panel_name = factor_panel_name
        self.returns_panel_name = returns_panel_name
        self.n_splits = n_splits
        self.train_years = train_years
        self.val_years = val_years
        self.min_ic_ir = min_ic_ir
        self.consistency_threshold = consistency_threshold
        self.output_name = output_name

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        from analysis_v2.ml.alpha_lab.evaluation.walk_forward import walk_forward_eval

        factor_wide = ctx.panel(self.factor_panel_name)
        returns_wide = ctx.panel(self.returns_panel_name)

        result = walk_forward_eval(
            name=self.name,
            expression=self.expression,
            factor_wide=factor_wide,
            returns_wide=returns_wide,
            n_splits=self.n_splits,
            train_years=self.train_years,
            val_years=self.val_years,
            min_ic_ir=self.min_ic_ir,
            consistency_threshold=self.consistency_threshold,
        )

        return pd.DataFrame(
            [{
                "factor_name": result.factor_name,
                "expression": result.expression,
                "n_splits": result.n_splits,
                "avg_train_ic_ir": result.avg_train_ic_ir,
                "avg_val_ic_ir": result.avg_val_ic_ir,
                "overall_ic_ir": result.overall_ic_ir,
                "consistency_score": result.consistency_score,
                "passed": result.passed,
                "error": result.error,
                "ic_drops": result.ic_drops,
            }],
        )


__all__ = ["WalkForwardComponent"]
