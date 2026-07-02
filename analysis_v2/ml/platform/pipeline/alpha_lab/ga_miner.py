"""GAMinerComponent — GA 因子挖掘 Component。

将 GA 挖掘包装为 platform Component。
依赖面板: factor_panel, returns_panel (由 Context 提供)
产出面板: ga_candidates (候选因子表)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.mining.multi_period_ga import run_multi_period_ga

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


class GAMinerComponent(ComponentBase):
    """GA 因子挖掘。

    从 Context 读取 factor_panel 和 returns_panel，
    产出候选因子表 (ga_candidates)。
    """

    meta = ComponentMeta(
        name="ga_miner",
        category="mining",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel"),
        description="GA-based factor mining",
    )

    def __init__(
        self,
        population_size: int = 80,
        n_generations: int = 25,
        max_depth: int = 6,
        top_k: int = 50,
        train_years: tuple[int, ...] = (2024, 2025),
        seed: int = 42,
        base_factors: list[str] | None = None,
        eval_sample_ratio: float = 0.1,
    ):
        self.population_size = population_size
        self.n_generations = n_generations
        self.max_depth = max_depth
        self.top_k = top_k
        self.train_years = train_years
        self.seed = seed
        self.base_factors = base_factors
        self.eval_sample_ratio = eval_sample_ratio

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = ctx.panel("factor_panel")
        rp = ctx.panel("returns_panel")

        train_mask = fp.index.get_level_values(0).year.isin(self.train_years)
        train_fp = fp.loc[train_mask]
        train_rp = rp.loc[train_mask]

        logger.info(
            "GA mining: pop=%d gen=%d depth=%d train_years=%s",
            self.population_size,
            self.n_generations,
            self.max_depth,
            self.train_years,
        )

        ga_result = run_multi_period_ga(
            factor_panel=train_fp,
            returns_panel=train_rp,
            base_factors=self.base_factors,
            population_size=self.population_size,
            n_generations=self.n_generations,
            max_depth=self.max_depth,
            eval_sample_ratio=self.eval_sample_ratio,
            seed=self.seed,
            period_mode="year",
        )

        if ga_result.error:
            logger.error("GA mining failed: %s", ga_result.error)
            empty = pd.DataFrame()
            empty.attrs["ga_summary"] = {
                "error": ga_result.error,
                "period_names": ga_result.period_names,
                "n_generations_run": ga_result.n_generations_run,
                "early_stopped": ga_result.early_stopped,
                "n_best_factors": 0,
            }
            return empty

        candidates = ga_result.best_factors[: self.top_k]
        rows = []
        ga_summary: dict[str, Any] = {
            "period_names": ga_result.period_names,
            "n_generations_run": ga_result.n_generations_run,
            "early_stopped": ga_result.early_stopped,
            "n_best_factors": len(ga_result.best_factors),
            "panel_shapes": {k: list(v) for k, v in ga_result.panel_shapes.items()},
        }
        for i, c in enumerate(candidates):
            rows.append(
                {
                    "expression": c.get("expression", ""),
                    "fitness": c.get("fitness", 0.0),
                    "rank": i + 1,
                    "complexity": c.get("complexity", 0),
                    "ic_ir_avg": c.get("ic_ir", 0.0),
                }
            )

        logger.info("GA produced %d candidates", len(rows))
        result_df = pd.DataFrame(rows)
        result_df.attrs["ga_summary"] = ga_summary
        return result_df
