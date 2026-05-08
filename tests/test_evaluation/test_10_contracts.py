"""Output format contract tests — validates dataclass fields, DataFrame schemas, serialization."""

import json

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation import (
    AlertSeverity, CapacityResult, EvaluationResult, Evaluator,
    FDRController, FactorMetadata, FactorMonitor, FactorRegistry,
    FactorScore, FactorScorer, FactorSelector, GroupReturnResult, ICResult,
    MonitoringAlert, OutOfSampleResult, OverfittingDetector,
    OverfittingResult, QualityGate,
    QualityGateResult, StabilityResult, build_returns_panel,
    create_summary_table, create_tear_sheet, panel_to_multiindex,
)


def _panel(n_dates=100, n_symbols=50, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    panel = pd.DataFrame(np.random.randn(n_dates, n_symbols), index=dates, columns=symbols)
    panel.index.name = "date"
    panel.columns.name = "symbol"
    return panel


@pytest.fixture
def eval_result():
    fp = _panel(100, 50, 42)
    close = 100 * (1 + fp.cumsum(axis=0) * 0.01)
    return Evaluator().evaluate(fp, close, factor_name="test")


@pytest.fixture
def qg_result():
    fp = _panel(100, 50, 42)
    rp = _panel(100, 50, 99)
    return QualityGate(config={"min_periods": 10}).validate_factor(fp, {1: rp})


class TestICResultContract:
    def test_all_fields(self, qg_result):
        ic = qg_result.ic_analysis
        for attr in ["ic_mean", "ic_std", "ic_ir", "ic_positive_ratio",
                      "ic_significance", "rolling_ic", "ic_decay",
                      "ic_by_period", "ic_half_life"]:
            assert hasattr(ic, attr), f"Missing ICResult.{attr}"
        assert isinstance(ic.ic_mean, float)
        assert isinstance(ic.ic_std, float)
        assert isinstance(ic.ic_ir, float)
        assert 0 <= ic.ic_positive_ratio <= 1
        assert 0 <= ic.ic_significance <= 1
        assert isinstance(ic.rolling_ic, pd.Series)
        assert isinstance(ic.ic_by_period, dict)


class TestGroupReturnContract:
    def test_all_fields(self, qg_result):
        grp = qg_result.group_analysis
        for attr in ["q1_return", "q5_return", "spread_return", "spread_t_stat",
                      "annualized_spread", "max_drawdown", "q_returns",
                      "monotonicity", "cumulative_returns"]:
            assert hasattr(grp, attr), f"Missing GroupReturnResult.{attr}"
        assert set(grp.q_returns.keys()) == {"Q1", "Q2", "Q3", "Q4", "Q5"}
        assert -1 <= grp.monotonicity <= 1
        assert grp.cumulative_returns is None or isinstance(grp.cumulative_returns, pd.Series)
        # Math: spread = Q5 - Q1
        assert abs(grp.spread_return - (grp.q5_return - grp.q1_return)) < 1e-10


class TestStabilityContract:
    def test_all_fields(self, qg_result):
        stb = qg_result.stability_analysis
        for attr in ["rolling_ic_mean", "rolling_ic_std", "seasonality_score",
                      "turnover_ratio", "rolling_ic_ts"]:
            assert hasattr(stb, attr), f"Missing StabilityResult.{attr}"


class TestCapacityContract:
    def test_all_fields(self, qg_result):
        cap = qg_result.capacity_analysis
        for attr in ["adv_based_capacity", "dollar_capacity", "position_limit",
                      "turnover_capacity", "coverage_ratio", "value_distribution"]:
            assert hasattr(cap, attr), f"Missing CapacityResult.{attr}"
        assert 0 <= cap.coverage_ratio <= 1
        for p in ["p5", "p25", "p50", "p75", "p95"]:
            assert p in cap.value_distribution


class TestQualityGateResultContract:
    def test_all_fields(self, qg_result):
        for attr in ["status", "score", "ic_analysis", "group_analysis",
                      "stability_analysis", "capacity_analysis", "warnings",
                      "recommendations"]:
            assert hasattr(qg_result, attr), f"Missing QualityGateResult.{attr}"
        assert qg_result.status in ("PASSED", "WARNING", "FAILED")
        assert 0 <= qg_result.score <= 100
        assert isinstance(qg_result.warnings, list)
        assert isinstance(qg_result.recommendations, list)


class TestEvaluationResultContract:
    def test_summary_columns(self, eval_result):
        summary = eval_result.summary()
        assert isinstance(summary, pd.DataFrame)
        required = {"factor_name", "ic_mean", "ic_ir", "spread_return", "score", "grade", "status"}
        assert required.issubset(set(summary.columns)), f"Missing: {required - set(summary.columns)}"

    def test_to_dict_json_serializable(self, eval_result):
        d = eval_result.to_dict()
        json.dumps(d, default=str)  # should not raise

    def test_all_sub_results(self, eval_result):
        assert eval_result.quality_gate is not None
        assert eval_result.score is not None
        assert eval_result.overfitting is not None
        assert eval_result.rolling_monitor is not None


class TestFactorScoreContract:
    def test_all_fields(self, qg_result):
        score = FactorScorer().score(qg_result, period=1)
        for attr in ["factor_name", "total_score", "grade", "dimension_scores", "ranking"]:
            assert hasattr(score, attr), f"Missing FactorScore.{attr}"
        assert 0 <= score.total_score <= 100
        assert isinstance(score.grade, str)
        for dim in ["ic", "ir", "spread", "stability", "capacity"]:
            assert dim in score.dimension_scores


class TestScoreBatchContract:
    def test_dataframe_format(self, qg_result):
        df = FactorScorer().score_batch({"f1": qg_result, "f2": qg_result})
        assert list(df.columns) == ["factor_name", "total_score", "grade", "ic", "ir", "spread", "stability", "capacity"]
        assert df.index.name == "rank"
        assert list(df.index) == [1, 2]
        assert df["total_score"].is_monotonic_decreasing


class TestFDRContract:
    def test_fdr_result_fields(self):
        fdr = FDRController(config={"min_tests": 3})
        result = fdr.correct_multiple_testing([0.001, 0.01, 0.5])
        for attr in ["original_pvalues", "corrected_pvalues", "rejected", "method", "alpha", "num_rejected"]:
            assert hasattr(result, attr)

    def test_oos_result_fields(self):
        fdr = FDRController()
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        result = fdr.out_of_sample_test(fp, rp)
        for attr in ["is_significant", "oos_performance", "degradation_ratio", "stability_score"]:
            assert hasattr(result, attr)


class TestOverfittingContract:
    def test_result_fields(self):
        od = OverfittingDetector()
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        result = od.detect_overfitting(fp, rp)
        for attr in ["is_overfitted", "confidence_level", "performance_comparison",
                      "feature_stability", "economic_robustness", "recommendations"]:
            assert hasattr(result, attr)
        assert isinstance(result.recommendations, list)


class TestMonitorAlertContract:
    def test_alert_fields(self):
        from datetime import datetime
        alert = MonitoringAlert(
            factor_id="test", severity=AlertSeverity.WARNING, message="test",
            metric_name="ic", current_value=0.5, threshold_value=0.3,
            timestamp=datetime.now(), action_required="review",
        )
        for attr in ["factor_id", "severity", "message", "metric_name",
                      "current_value", "threshold_value", "timestamp", "action_required"]:
            assert hasattr(alert, attr)
        assert isinstance(alert.severity, AlertSeverity)


class TestFactorMetadataContract:
    def test_roundtrip(self):
        meta = FactorMetadata(
            factor_id="f1", display_name="F1", data_source="mock",
            version="1.0", created_at="2024-01-01", author="tester",
            construction={"window": 20}, publication_lag_days=0,
            effective_from="2024-01-01", coverage_universe="all",
            validation_results={"ic": 0.05}, status="testing",
            decay_threshold_ic=0.0, review_frequency_days=30,
        )
        d = meta.to_dict()
        restored = FactorMetadata.from_dict(d)
        assert restored.factor_id == meta.factor_id
        assert restored.construction == meta.construction


class TestRegistryReportContract:
    def test_report_columns(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            reg = FactorRegistry(td)
            meta = FactorMetadata(
                factor_id="f1", display_name="F1", data_source="mock",
                version="1.0", created_at="2024-01-01", author="tester",
                construction={}, publication_lag_days=0, effective_from="2024-01-01",
                coverage_universe="all", validation_results={}, status="production",
                decay_threshold_ic=0.0, review_frequency_days=30,
            )
            reg.register_factor("f1", meta)
            df = reg.generate_report()
            for col in ["factor_id", "display_name", "status", "ic_mean", "coverage"]:
                assert col in df.columns


class TestTearSheetContract:
    def test_returns_figure(self, qg_result):
        fig = create_tear_sheet(qg_result, title="Test")
        assert fig is not None
        assert len(fig.axes) > 0

    def test_save_to_path(self, qg_result, tmp_path):
        p = tmp_path / "tear.png"
        create_tear_sheet(qg_result, save_path=str(p))
        assert p.exists()


class TestSummaryTableContract:
    def test_single_row(self, qg_result):
        df = create_summary_table(qg_result)
        assert len(df) == 1
        for col in ["status", "score", "ic_mean", "ic_ir", "spread", "monotonicity", "coverage"]:
            assert col in df.columns


class TestDataContract:
    def test_panel_to_multiindex_format(self):
        fp = _panel(10, 5, 42)
        s = panel_to_multiindex(fp, "test")
        assert isinstance(s, pd.Series)
        assert isinstance(s.index, pd.MultiIndex)
        assert s.index.names == ["date", "asset"]
        assert s.name == "test"

    def test_build_returns_panel_dict(self):
        close = _panel(50, 5, 42)
        rp = build_returns_panel(close, periods=[1, 5])
        assert isinstance(rp, dict)
        for p, df in rp.items():
            assert isinstance(df.index, pd.DatetimeIndex)
            assert pd.api.types.is_string_dtype(df.columns) or df.columns.dtype == object


class TestSelectorContract:
    def test_select_returns_list(self, qg_result):
        df = FactorScorer().score_batch({"f1": qg_result})
        selected = FactorSelector.select(df)
        assert isinstance(selected, list)

    def test_rank_returns_dataframe(self, qg_result):
        df = FactorScorer().score_batch({"f1": qg_result})
        ranked = FactorSelector.rank(df)
        assert isinstance(ranked, pd.DataFrame)
