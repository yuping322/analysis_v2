"""AlphaLabPipeline — orchestrate GA mining → evaluation → A+ grading → backtest → report."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.core.config import TEMP_ALPHA_LAB_DIR
from analysis_v2.ml.platform.evaluators.config import AlphaLabConfig
from analysis_v2.ml.platform.pipeline.alpha_lab.backtest import FactorBacktestComponent
from analysis_v2.ml.platform.pipeline.alpha_lab.data_loader import (
    create_initial_context,
    prescreen_base_factors,
)
from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
    FactorEvaluatorComponent,
)
from analysis_v2.ml.platform.pipeline.alpha_lab.ga_miner import GAMinerComponent
from analysis_v2.ml.platform.pipeline.alpha_lab.grader import APlusGraderComponent
from analysis_v2.ml.platform.pipeline.alpha_lab.registrar import (
    ChampionRegistrarComponent,
)
from analysis_v2.ml.platform.pipeline.alpha_lab.report import ReportComponent
from analysis_v2.ml.platform.pipeline.builder import PipelineBuilder
from analysis_v2.ml.platform.protocols.component import Lifecycle
from analysis_v2.ml.platform.registry import registry

logger = logging.getLogger(__name__)


@dataclass
class AlphaLabResult:
    """alpha_lab run 的总体结果。与旧 alpha_lab_runner 相同契约。"""

    run_id: str
    config: dict[str, Any]
    n_candidates_evaluated: int = 0
    n_after_dedup: int = 0
    n_registered: int = 0
    n_a_plus: int = 0
    a_plus_factors: list[dict[str, Any]] = field(default_factory=list)
    top_factors: list[dict[str, Any]] = field(default_factory=list)
    all_factor_scores: list[dict[str, Any]] = field(default_factory=list)
    backtest_results: list[dict[str, Any]] = field(default_factory=list)
    ga_summary: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    output_dir: Path | None = None
    elapsed_seconds: float = 0.0
    started_at: str = ""
    finished_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.output_dir is not None:
            d["output_dir"] = str(self.output_dir)
        return d


class AlphaLabPipeline:
    """Builtin pipeline: alpha_lab using platform Components + PipelineBuilder.

    Usage::

        from analysis_v2.ml.platform.pipeline.alpha_lab import AlphaLabPipeline

        result = AlphaLabPipeline.run(config=AlphaLabConfig(...))
    """

    @classmethod
    def run(
        cls,
        config: AlphaLabConfig | None = None,
        output_dir: Path | None = None,
    ) -> AlphaLabResult:
        """Execute the full alpha_lab pipeline."""
        cfg = config or AlphaLabConfig()
        t0 = time.time()
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        started_at = datetime.now(timezone.utc).isoformat()

        out_root = (
            Path(output_dir) if output_dir else TEMP_ALPHA_LAB_DIR / f"run_{run_id}"
        )
        out_root.mkdir(parents=True, exist_ok=True)

        result = AlphaLabResult(
            run_id=run_id,
            config=cfg.to_dict(),
            started_at=started_at,
            output_dir=out_root,
        )

        logger.info("=" * 80)
        logger.info("AlphaLabPipeline run: %s (output=%s)", run_id, out_root)
        logger.info(
            "Years: %s, train_years: %s, OOS year: %d",
            cfg.years,
            cfg.train_years,
            cfg.oos_year,
        )
        logger.info(
            "GA: pop=%d gen=%d depth=%d top_k=%d",
            cfg.population_size,
            cfg.n_generations,
            cfg.max_depth,
            cfg.top_k,
        )
        logger.info("=" * 80)

        # ------------------------------------------------------------------
        # Phase A: Data loading
        # ------------------------------------------------------------------
        logger.info("[Phase A] Loading factor panel for years %s", cfg.years)
        try:
            ctx = create_initial_context(cfg, run_id, str(out_root))
        except Exception as e:
            logger.exception("[Phase A] Failed to load panel: %s", e)
            result.errors.append(f"panel_load: {e}")
            result.finished_at = datetime.now(timezone.utc).isoformat()
            result.elapsed_seconds = time.time() - t0
            return result

        ga_base_factors = prescreen_base_factors(
            ctx.panel("factor_panel"),
            ctx.panel("returns_panel"),
            top_k=cfg.top_k_base_factors,
        )

        # ------------------------------------------------------------------
        # Phase B: Register Components + build/run pipeline
        # ------------------------------------------------------------------
        logger.info("[Phase B] Building pipeline DAG...")

        registry.clear()
        registry.register(
            GAMinerComponent(
                population_size=cfg.population_size,
                n_generations=cfg.n_generations,
                max_depth=cfg.max_depth,
                top_k=cfg.top_k,
                train_years=cfg.train_years,
                seed=cfg.seed,
                base_factors=ga_base_factors,
                eval_sample_ratio=0.1,
            )
        )
        registry.register(FactorEvaluatorComponent(corr_threshold=cfg.corr_threshold))
        registry.register(
            APlusGraderComponent(
                years=cfg.years,
                pools=cfg.pools,
                criteria_preset=cfg.criteria_preset,
            )
        )
        registry.register(ChampionRegistrarComponent())
        registry.register(FactorBacktestComponent(top_k=10))
        registry.register(ReportComponent(output_path=out_root / "report.md"))

        builder = PipelineBuilder()
        builder.add("ga_miner", depends_on=[])
        builder.add("factor_evaluator", depends_on=["ga_miner"])
        builder.add("a_plus_grader", depends_on=["factor_evaluator"])
        builder.add("champion_registrar", depends_on=["a_plus_grader"])
        builder.add("factor_backtest", depends_on=["a_plus_grader"])
        builder.add("report_generator", depends_on=["a_plus_grader", "factor_backtest"])

        logger.info("Pipeline order: %s", builder.order)

        for lc in (Lifecycle.CORE, Lifecycle.EXPERIMENTAL, Lifecycle.PERIPHERY):
            ctx = builder.run(ctx, lifecycle_filter=lc)

        # ------------------------------------------------------------------
        # Phase C: Extract results from Context into AlphaLabResult
        # ------------------------------------------------------------------
        logger.info("[Phase C] Extracting results...")

        if ctx.has_panel("ga_candidates"):
            result.n_candidates_evaluated = len(ctx.panel("ga_candidates"))
            ga_panel = ctx.panel("ga_candidates")
            if hasattr(ga_panel, "attrs") and ga_panel.attrs.get("ga_summary"):
                result.ga_summary = ga_panel.attrs["ga_summary"]

        if ctx.has_panel("evaluation"):
            eval_df = ctx.panel("evaluation")
            result.n_after_dedup = len(eval_df)
            result.all_factor_scores = eval_df.to_dict("records")

        if ctx.has_panel("a_plus_scores"):
            scores_df = ctx.panel("a_plus_scores")
            a_plus_mask = (
                scores_df["is_a_plus"] == True
                if "is_a_plus" in scores_df.columns
                else pd.Series(False, index=scores_df.index)
            )
            result.a_plus_factors = (
                scores_df[a_plus_mask].to_dict("records") if a_plus_mask.any() else []
            )
            result.n_a_plus = len(result.a_plus_factors)
            if "total_score" in scores_df.columns:
                result.top_factors = (
                    scores_df.sort_values("total_score", ascending=False)
                    .head(20)
                    .to_dict("records")
                )

        if ctx.has_panel("registration_result"):
            reg_df = ctx.panel("registration_result")
            if "n_registered" in reg_df.columns and len(reg_df) > 0:
                result.n_registered = int(reg_df["n_registered"].iloc[0])

        if ctx.has_panel("factor_backtest"):
            result.backtest_results = ctx.panel("factor_backtest").to_dict("records")

        meta_errors = ctx.metadata.get("errors", [])
        if meta_errors:
            result.errors.extend(meta_errors)

        # ------------------------------------------------------------------
        # Save result.json
        # ------------------------------------------------------------------
        result.finished_at = datetime.now(timezone.utc).isoformat()
        result.elapsed_seconds = time.time() - t0

        try:
            (out_root / "result.json").write_text(
                json.dumps(result.to_dict(), indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
        except Exception as e:
            logger.warning("Failed to save result.json: %s", e)

        logger.info("=" * 80)
        logger.info(
            "AlphaLabPipeline done in %.1fs — %d A+ / %d candidates (%d registered)",
            result.elapsed_seconds,
            result.n_a_plus,
            result.n_after_dedup,
            result.n_registered,
        )
        logger.info("=" * 80)
        return result


__all__ = ["AlphaLabPipeline", "AlphaLabResult"]
