"""Tests for evaluation/core.py - Evaluator integration tests."""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation import Evaluator, EvaluationResult, QualityGate


class TestEvaluator:
    def test_evaluate_flow(self, strong_factor_panel, close_panel, returns_panel):
        evaluator = Evaluator()
        result = evaluator.evaluate(
            strong_factor_panel, close_panel, factor_name="test_factor"
        )
        assert isinstance(result, EvaluationResult)
        assert result.quality_gate is not None
        assert result.score is not None
        assert result.overfitting is not None
        assert result.rolling_monitor is not None

    def test_evaluate_summary(self, strong_factor_panel, close_panel, returns_panel):
        evaluator = Evaluator()
        result = evaluator.evaluate(strong_factor_panel, close_panel)
        summary = result.summary()
        assert isinstance(summary, pd.DataFrame)
        assert "factor_name" in summary.columns
        assert "ic_mean" in summary.columns
        assert "grade" in summary.columns

    def test_evaluate_batch_ranking(
        self, strong_factor_panel, random_factor_panel, close_panel, returns_panel
    ):
        factors = {"good": strong_factor_panel, "bad": random_factor_panel}
        evaluator = Evaluator()
        results = evaluator.evaluate_batch(factors, close_panel)
        assert len(results) == 2
        good_score = results["good"].score.total_score
        bad_score = results["bad"].score.total_score
        assert good_score >= bad_score, (
            f"Expected good({good_score}) >= bad({bad_score})"
        )

    def test_quick_score(self, strong_factor_panel, close_panel, returns_panel):
        evaluator = Evaluator()
        result = evaluator.quick_score(strong_factor_panel, close_panel, "test")
        assert isinstance(result, dict)
        assert "ic_mean" in result
        assert "total_score" in result
        assert "grade" in result

    def test_monitor(self, strong_factor_panel, returns_panel):
        evaluator = Evaluator()
        qg = QualityGate(config={"min_periods": 10}).validate_factor(
            strong_factor_panel, returns_panel
        )
        alerts = evaluator.monitor(
            "test",
            ic_series=qg.ic_analysis.rolling_ic,
            coverage_series=pd.Series(np.ones(100)),
        )
        assert isinstance(alerts, list)

    def test_apply_fdr(
        self, strong_factor_panel, returns_panel, random_factor_panel
    ):
        evaluator = Evaluator()
        qg = QualityGate(config={"min_periods": 10})
        good = qg.validate_factor(strong_factor_panel, returns_panel)
        bad = qg.validate_factor(random_factor_panel, returns_panel)
        corrected = evaluator.apply_fdr([good, bad])
        assert len(corrected) == 2

    def test_evaluate_no_crash_empty(self):
        evaluator = Evaluator()
        empty = pd.DataFrame()
        result = evaluator.evaluate(empty, empty, factor_name="empty")
        assert isinstance(result, EvaluationResult)

    def test_evaluate_batch_partial_failure(self, strong_factor_panel, close_panel):
        factors = {"good": strong_factor_panel, "bad": "invalid_data"}  # type: ignore
        evaluator = Evaluator()
        results = evaluator.evaluate_batch(factors, close_panel)
        assert "good" in results
        assert "bad" in results

    def test_rolling_monitor_values(self, strong_factor_panel, returns_panel):
        evaluator = Evaluator()
        qg = QualityGate(config={"min_periods": 10}).validate_factor(
            strong_factor_panel, returns_panel
        )
        rm = evaluator._rolling_check(qg)
        assert isinstance(rm.roll_ic, float)
        assert isinstance(rm.roll_ir, float)

    def test_output_dir_created(self, tmp_path):
        output = tmp_path / "eval_output"
        evaluator = Evaluator(output_dir=str(output))
        assert output.exists()
