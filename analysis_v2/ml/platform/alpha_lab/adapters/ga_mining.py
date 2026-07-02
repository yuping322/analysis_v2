"""GAMiningComponent — wrap alpha_lab GA mining as a platform Component."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform.protocols.component import ComponentBase, ComponentMeta


class GAMiningComponent(ComponentBase):
    """Wrap ``analysis_v2.ml.alpha_lab.mining.run_multi_period_ga`` as a Component.

    Expects panels ``factor_panel`` and ``returns_panel`` (both MultiIndex
    ``(date, symbol)``) in the :class:`~.Context`.  Produces a panel named
    ``ga_mining`` with a single row containing the raw result dict.

    Parameters
    ----------
    panel_name : str
        Context panel key for the factor panel (default ``"factor_panel"``).
    returns_panel_name : str
        Context panel key for the returns panel (default ``"returns_panel"``).
    population_size : int
    n_generations : int
    max_depth : int
    eval_sample_ratio : float
    seed : int
    period_mode : str
        ``"year"`` for per-year periods, ``"all"`` for single period.
    output_name : str
        Context panel key for the result (default ``"ga_mining"``).
    """

    meta = ComponentMeta(
        name="ga_mining",
        category="research",
        lifecycle="EXPERIMENTAL",
        description="GA factor mining (multi-period, wraps alpha_lab run_multi_period_ga)",
    )

    def __init__(  # noqa: PLR0913
        self,
        panel_name: str = "factor_panel",
        returns_panel_name: str = "returns_panel",
        population_size: int = 80,
        n_generations: int = 25,
        max_depth: int = 5,
        eval_sample_ratio: float = 0.5,
        seed: int = 42,
        period_mode: str = "year",
        output_name: str = "ga_mining",
    ) -> None:
        self.panel_name = panel_name
        self.returns_panel_name = returns_panel_name
        self.population_size = population_size
        self.n_generations = n_generations
        self.max_depth = max_depth
        self.eval_sample_ratio = eval_sample_ratio
        self.seed = seed
        self.period_mode = period_mode
        self.output_name = output_name

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        from analysis_v2.ml.alpha_lab.mining import run_multi_period_ga

        factor_panel = ctx.panel(self.panel_name)
        returns_panel = ctx.panel(self.returns_panel_name)

        result = run_multi_period_ga(
            factor_panel=factor_panel,
            returns_panel=returns_panel,
            population_size=self.population_size,
            n_generations=self.n_generations,
            max_depth=self.max_depth,
            eval_sample_ratio=self.eval_sample_ratio,
            seed=self.seed,
            period_mode=self.period_mode,
        )

        return pd.DataFrame(
            [{"n_best": len(result.best_factors),
              "n_periods": len(result.period_names),
              "error": result.error,
              "best_factors": result.best_factors,
              "period_names": result.period_names,
              "pop_size": result.population_size,
              "n_generations": result.n_generations_run,
              "early_stopped": result.early_stopped}],
        )


__all__ = ["GAMiningComponent"]
