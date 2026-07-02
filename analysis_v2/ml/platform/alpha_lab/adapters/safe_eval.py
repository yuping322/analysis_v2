"""SafeEvalComponent — wrap alpha_lab safe_eval as a platform Component."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform.protocols.component import ComponentBase, ComponentMeta


class SafeEvalComponent(ComponentBase):
    """Evaluate a factor expression and produce a wide panel.

    Wraps ``analysis_v2.ml.alpha_lab.evaluation.safe_eval.safe_eval_factor``
    as a :class:`~.Component` so the result becomes available in the
    :class:`~.Context` for downstream components (backtesting, grading, etc.).

    Parameters
    ----------
    expression : str
        Factor expression (e.g. ``"rank(sma(close, 20))"``).
    panel_name : str
        Context panel key for the MultiIndex ``(date, symbol)`` factor panel
        (default ``"factor_panel"``).
    extra_panel_name : str | None
        Optional extra panel key (e.g. close data for expression eval).
    output_name : str
        Context panel key for the result wide panel (default
        ``"evaluated_factor"``).
    """

    meta = ComponentMeta(
        name="safe_eval",
        category="research",
        lifecycle="EXPERIMENTAL",
        description="Evaluate a factor expression via safe_eval (wraps alpha_lab safe_eval_factor)",
    )

    def __init__(
        self,
        expression: str,
        panel_name: str = "factor_panel",
        extra_panel_name: str | None = None,
        output_name: str = "evaluated_factor",
    ) -> None:
        self.expression = expression
        self.panel_name = panel_name
        self.extra_panel_name = extra_panel_name
        self.output_name = output_name

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        from analysis_v2.ml.alpha_lab.evaluation.safe_eval import safe_eval_factor

        panel = ctx.panel(self.panel_name)
        extra_panel = ctx.panel(self.extra_panel_name) if self.extra_panel_name else None

        result = safe_eval_factor(self.expression, panel, extra_panel=extra_panel)
        if result is None:
            msg = (
                f"SafeEvalComponent: expression {self.expression!r} "
                f"returned None (check AST validity or column references)"
            )
            raise ValueError(msg)

        return result


__all__ = ["SafeEvalComponent"]
