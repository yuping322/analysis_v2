"""APlusGraderComponent — A+ 评级 Component。

对去重后的候选因子做多池 A+ 复合评级。
依赖面板: factor_panel, returns_panel, evaluation (来自 factor_evaluator)
产出面板: a_plus_scores (平坦化的 APlusScore 表)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.evaluators.a_plus_grader import grade_a_plus
from analysis_v2.ml.platform.evaluators.config import APlusCriteria

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


class APlusGraderComponent(ComponentBase):
    """对 factor_evaluator 产出的候选因子做 A+ 多池评级。"""

    meta = ComponentMeta(
        name="a_plus_scores",
        category="evaluation",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel", "evaluation"),
        description="A+ grade evaluated candidates across multiple pools",
    )

    def __init__(
        self,
        years: tuple[int, ...] = (2024, 2025, 2026),
        pools: tuple[str, ...] = ("HS300", "ZZ500", "ZZ1000", "ALL"),
        criteria_preset: str = "balanced",
        extra_panel_name: str = "close_panel",
    ):
        self.years = years
        self.pools = pools
        self.criteria = APlusCriteria.from_preset(criteria_preset)
        self.extra_panel_name = extra_panel_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        eval_df = ctx.panel("evaluation")
        fp = ctx.panel("factor_panel")
        rp = ctx.panel("returns_panel")
        cp = (
            ctx.panel(self.extra_panel_name)
            if ctx.has_panel(self.extra_panel_name)
            else None
        )

        rows: list[dict[str, Any]] = []
        for i, (_, cand) in enumerate(eval_df.iterrows()):
            expr = cand.get("expression", "")
            if not expr:
                continue
            score = grade_a_plus(
                name=f"al_candidate_{i + 1:03d}",
                expression=expr,
                factor_panel=fp,
                returns_panel=rp,
                complexity=int(cand.get("complexity", 0)),
                years=self.years,
                pools=self.pools,
                panel_for_universe=fp,
                criteria=self.criteria,
                extra_panel=cp,
            )
            d = score.to_dict()
            flat: dict[str, Any] = {}
            for k, v in d.items():
                if k == "period_stats":
                    for pname, pstat in (v or {}).items():
                        flat[f"ir_{pname}"] = (
                            getattr(pstat, "ic_ir", 0)
                            if not isinstance(pstat, dict)
                            else pstat.get("ic_ir", 0)
                        )
                        flat[f"ic_mean_{pname}"] = (
                            getattr(pstat, "ic_mean", 0)
                            if not isinstance(pstat, dict)
                            else pstat.get("ic_mean", 0)
                        )
                elif k == "pool_scores":
                    for pname, ps in (v or {}).items():
                        flat[f"pool_{pname}_ir"] = (
                            getattr(ps, "ic_ir", 0)
                            if not isinstance(ps, dict)
                            else ps.get("ic_ir", 0)
                        )
                        flat[f"pool_{pname}_passed"] = (
                            getattr(ps, "passed", False)
                            if not isinstance(ps, dict)
                            else ps.get("passed", False)
                        )
                elif k == "anti_overfit" and v is not None:
                    ao = (
                        v.to_dict()
                        if hasattr(v, "to_dict")
                        else (v if isinstance(v, dict) else {})
                    )
                    flat["ao_score"] = ao.get("score", 0)
                    flat["ao_recommendation"] = ao.get("recommendation", "")
                else:
                    flat[k] = str(v) if isinstance(v, list) else v
            rows.append(flat)

        result = pd.DataFrame(rows)
        n_a_plus = (
            int(result["is_a_plus"].sum()) if "is_a_plus" in result.columns else 0
        )
        logger.info("A+ grading: %d candidates, %d A+", len(result), n_a_plus)
        return result
