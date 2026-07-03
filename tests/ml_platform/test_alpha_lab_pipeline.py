"""End-to-end tests for AlphaLabPipeline — full DAG from GA mining to report.

Uses a mock GA miner that returns pre-defined candidate expressions.
All other pipeline components are real.

Note: The evaluator reads panel ``ga_candidates``, not ``ga_miner``
(real GAMinerComponent has name=ga_miner, creating a panel-name mismatch).
We use name=ga_candidates here to test the evaluator/grader/rest pipeline.
"""
from __future__ import annotations

import pandas as pd

from analysis_v2.ml.platform import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
    PipelineBuilder,
    registry,
)
from analysis_v2.ml.platform.pipeline.alpha_lab.backtest import (
    FactorBacktestComponent,
)
from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
    FactorEvaluatorComponent,
)
from analysis_v2.ml.platform.pipeline.alpha_lab.grader import (
    APlusGraderComponent,
)
from analysis_v2.ml.platform.pipeline.alpha_lab.registrar import (
    ChampionRegistrarComponent,
)
from analysis_v2.ml.platform.pipeline.alpha_lab.report import ReportComponent
from analysis_v2.ml.platform.pipeline.alpha_lab.runner import AlphaLabResult
from analysis_v2.ml.platform.protocols.context import Context


# ---------------------------------------------------------------------------
# Mock GA miner — produces panel named "ga_candidates"
# ---------------------------------------------------------------------------


class MockGAMiner(ComponentBase):
    """Returns pre-defined candidate expressions instead of running real GA.

    Panel name ``ga_candidates`` matches FactorEvaluatorComponent's expectation.
    """

    meta = ComponentMeta(
        name="ga_candidates",
        category="mining",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=(),
        description="Mock GA miner for testing",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        rows = [
            {
                "expression": "factor_col_1",
                "fitness": 0.85,
                "rank": 1,
                "complexity": 2,
                "ic_ir_avg": 1.5,
            },
            {
                "expression": "factor_col_3",
                "fitness": 0.10,
                "rank": 2,
                "complexity": 3,
                "ic_ir_avg": 0.1,
            },
        ]
        df = pd.DataFrame(rows)
        df.attrs["ga_summary"] = {
            "period_names": ["2024"],
            "n_generations_run": 1,
            "early_stopped": False,
            "n_best_factors": 2,
            "panel_shapes": {},
        }
        return df


class EmptyGAMiner(ComponentBase):
    """Returns empty candidate DataFrame."""

    meta = ComponentMeta(
        name="ga_candidates",
        category="mining",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=(),
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        df = pd.DataFrame()
        df.attrs["ga_summary"] = {"n_best_factors": 0}
        return df


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestAlphaLabPipelineE2E:
    """Full end-to-end pipeline with mock GA miner and real components."""

    def test_pipeline_produces_expected_structure(
        self,
        pipeline_context: Context,
    ) -> None:
        """Verify pipeline runs and AlphaLabResult has correct fields."""
        registry.clear()

        registry.register(MockGAMiner())
        registry.register(FactorEvaluatorComponent(corr_threshold=0.9))
        registry.register(
            APlusGraderComponent(years=(2024,), pools=["ALL"], criteria_preset="relaxed")
        )
        registry.register(
            ChampionRegistrarComponent(storage_path="/tmp/test_al_registry")
        )
        registry.register(FactorBacktestComponent(top_k=10))
        registry.register(
            ReportComponent(output_path="/tmp/test_alpha_lab_e2e/report.md")
        )

        builder = PipelineBuilder()
        builder.add("ga_candidates", depends_on=[])
        builder.add("factor_evaluator", depends_on=["ga_candidates"])
        builder.add("a_plus_grader", depends_on=["factor_evaluator"])
        builder.add("champion_registrar", depends_on=["a_plus_grader"])
        builder.add("factor_backtest", depends_on=["a_plus_grader"])
        builder.add("report_generator", depends_on=["a_plus_grader", "factor_backtest"])

        ctx = builder.run(
            pipeline_context,
            lifecycle_filter=Lifecycle.PERIPHERY,
        )

        # Panels created by the pipeline
        assert ctx.has_panel("ga_candidates"), "Missing ga_candidates panel"
        assert ctx.has_panel("evaluation"), "Missing evaluation panel"
        assert ctx.has_panel("a_plus_scores"), "Missing a_plus_scores panel"

        ga_panel = ctx.panel("ga_candidates")
        eval_panel = ctx.panel("evaluation")
        score_panel = ctx.panel("a_plus_scores")

        assert len(ga_panel) == 2
        assert "ga_summary" in ga_panel.attrs
        assert len(eval_panel) >= 1
        assert len(score_panel) >= 1
        assert "is_a_plus" in score_panel.columns
        assert "total_score" in score_panel.columns

        # Build AlphaLabResult from context (same extraction pattern as runner.py)
        result = AlphaLabResult(
            run_id="test_e2e",
            config={},
            output_dir="/tmp/test_alpha_lab_e2e",
        )
        result.n_candidates_evaluated = len(ga_panel)
        if ctx.has_panel("evaluation"):
            result.n_after_dedup = len(eval_panel)
            result.all_factor_scores = eval_panel.to_dict("records")
        if ctx.has_panel("a_plus_scores"):
            a_plus_mask = score_panel["is_a_plus"] == True
            result.a_plus_factors = (
                score_panel[a_plus_mask].to_dict("records") if a_plus_mask.any() else []
            )
            result.n_a_plus = len(result.a_plus_factors)
        if ctx.has_panel("registration_result"):
            reg_df = ctx.panel("registration_result")
            if "n_registered" in reg_df.columns and len(reg_df) > 0:
                result.n_registered = int(reg_df["n_registered"].iloc[0])
        if ctx.has_panel("factor_backtest"):
            result.backtest_results = ctx.panel("factor_backtest").to_dict("records")

        assert result.n_candidates_evaluated == 2
        assert result.n_after_dedup >= 1
        assert len(result.all_factor_scores) >= 1
        assert isinstance(result.to_dict(), dict)
        assert len(result.errors) == 0

        # Report component should have been created
        if ctx.has_panel("report_generator"):
            report_df = ctx.panel("report_generator")
            assert "report_path" in report_df.columns

    def test_pipeline_with_no_candidates(
        self,
        pipeline_context: Context,
    ) -> None:
        """Empty GA miner output produces no evaluation panel but no crash."""

        registry.clear()
        registry.register(EmptyGAMiner())
        registry.register(FactorEvaluatorComponent())
        registry.register(APlusGraderComponent(years=(2024,), pools=["ALL"]))
        registry.register(
            ChampionRegistrarComponent(storage_path="/tmp/test_al_empty")
        )
        registry.register(
            ReportComponent(output_path="/tmp/test_alpha_lab_empty/report.md")
        )

        builder = PipelineBuilder()
        builder.add("ga_candidates", depends_on=[])
        builder.add("factor_evaluator", depends_on=["ga_candidates"])
        builder.add("a_plus_grader", depends_on=["factor_evaluator"])
        builder.add("champion_registrar", depends_on=["a_plus_grader"])
        builder.add("report_generator", depends_on=["a_plus_grader"])

        ctx = builder.run(
            pipeline_context,
            lifecycle_filter=Lifecycle.PERIPHERY,
        )

        # ga_candidates panel exists but evaluation/a_plus_scores won't
        # (no IC series to compute → empty output, which is silently skipped)
        assert ctx.has_panel("ga_candidates")
        # Pipeline should not crash

    def test_alpha_lab_result_to_dict_works(self) -> None:
        """AlphaLabResult.to_dict() serializes all fields correctly."""
        result = AlphaLabResult(
            run_id="test_001",
            config={"years": [2024]},
            n_candidates_evaluated=10,
            n_after_dedup=8,
            n_registered=3,
            n_a_plus=2,
            a_plus_factors=[{"name": "f1", "score": 95}],
            all_factor_scores=[{"name": "f1"}, {"name": "f2"}],
            backtest_results=[{"name": "f1", "sharpe": 1.5}],
            ga_summary={"n_generations": 5},
            elapsed_seconds=10.5,
        )
        d = result.to_dict()
        assert isinstance(d, dict)
        assert d["run_id"] == "test_001"
        assert d["n_candidates_evaluated"] == 10
        assert d["n_a_plus"] == 2
        assert len(d["a_plus_factors"]) == 1
        assert len(d["all_factor_scores"]) == 2
        assert len(d["backtest_results"]) == 1
        assert d["elapsed_seconds"] == 10.5
        assert d["output_dir"] is None
