"""ReportComponent — alpha_lab markdown 报告生成 Component。

依赖面板: a_plus_scores, factor_backtest (可选)
产出面板: report_path (单行单列 DataFrame 记录报告路径)

PERIPHERY 级别: 不缓存，静默跳过。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.reporting import generate_alpha_lab_report

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


class ReportComponent(ComponentBase):
    """从 a_plus_scores + backtest_results 生成 markdown 报告。"""

    meta = ComponentMeta(
        name="report_generator",
        category="report",
        lifecycle=Lifecycle.PERIPHERY,
        depends_on=("a_plus_scores",),
        description="Generate alpha_lab markdown report",
    )

    def __init__(self, output_path: str | Path | None = None):
        self.output_path = Path(output_path) if output_path else None

    def __call__(self, ctx: Context) -> pd.DataFrame:
        scores = ctx.panel("a_plus_scores")
        bt = (
            ctx.panel("factor_backtest")
            if ctx.has_panel("factor_backtest")
            else pd.DataFrame()
        )

        meta_ctx = ctx.metadata
        run_id = ctx.run_id
        output_dir = meta_ctx.get("output_dir")

        out_path = self.output_path
        if out_path is None and output_dir:
            out_path = Path(output_dir) / "report.md"
        if out_path is None:
            out_path = Path(f"alpha_lab_report_{run_id}.md")

        result_data: dict[str, Any] = {
            "run_id": run_id,
            "config": meta_ctx.get("config", {}),
            "n_candidates_evaluated": meta_ctx.get("n_candidates_evaluated", 0),
            "n_after_dedup": meta_ctx.get("n_after_dedup", 0),
            "n_a_plus": (
                int(scores["is_a_plus"].sum()) if "is_a_plus" in scores.columns else 0
            ),
            "n_registered": meta_ctx.get("n_registered", 0),
            "a_plus_factors": (
                scores[scores["is_a_plus"] == True].to_dict("records")
                if "is_a_plus" in scores.columns
                else []
            ),
            "top_factors": (
                scores.sort_values("total_score", ascending=False)
                .head(20)
                .to_dict("records")
                if "total_score" in scores.columns
                else []
            ),
            "all_factor_scores": scores.to_dict("records"),
            "backtest_results": bt.to_dict("records") if len(bt) else [],
            "ga_summary": meta_ctx.get("ga_summary", {}),
            "errors": meta_ctx.get("errors", []),
            "elapsed_seconds": meta_ctx.get("elapsed_seconds", 0.0),
            "started_at": meta_ctx.get("started_at", ""),
            "finished_at": meta_ctx.get("finished_at", ""),
            "output_dir": str(output_dir) if output_dir else "",
        }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        generate_alpha_lab_report(result_data, out_path)

        logger.info("Report generated: %s", out_path)
        return pd.DataFrame({"report_path": [str(out_path)]})
