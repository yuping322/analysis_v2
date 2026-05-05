"""Tests for configuration isolation, state management, and instance independence."""

import copy
import tempfile
import threading

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation import (
    Evaluator, FDRController, FactorMetadata, FactorMonitor,
    FactorRegistry, FactorScorer, OverfittingDetector, QualityGate,
)


def _panel(n_dates=100, n_symbols=50, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    return pd.DataFrame(np.random.randn(n_dates, n_symbols), index=dates, columns=symbols)


def _make_meta(fid):
    return FactorMetadata(
        factor_id=fid, display_name=fid, data_source="mock",
        version="1.0", created_at="2024-01-01", author="tester",
        construction={}, publication_lag_days=0, effective_from="2024-01-01",
        coverage_universe="all", validation_results={}, status="testing",
        decay_threshold_ic=0.0, review_frequency_days=30,
    )


class TestConfigIsolation:
    def test_quality_gate_instance_isolation(self):
        qg1 = QualityGate(config={"groups": 3, "min_periods": 10})
        qg2 = QualityGate(config={"groups": 10, "min_periods": 50})
        assert qg1.config != qg2.config
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        r1 = qg1.validate_factor(fp, {1: rp})
        r2 = qg2.validate_factor(fp, {1: rp})
        assert r1.group_analysis.q_returns.keys() != r2.group_analysis.q_returns.keys()
        assert len(r1.group_analysis.q_returns) == 3
        assert len(r2.group_analysis.q_returns) == 10

    def test_config_deep_copy(self):
        cfg = {"groups": 5, "min_periods": 30}
        qg = QualityGate(config=cfg)
        cfg["groups"] = 99
        assert qg.config["groups"] == 5

    def test_default_config_unmodified(self):
        default_groups = QualityGate().config["groups"]
        qg = QualityGate(config={"groups": 3})
        assert qg.config["groups"] == 3
        qg2 = QualityGate()
        assert qg2.config["groups"] == default_groups

    def test_empty_config_fallback(self):
        qg = QualityGate(config={})
        assert qg.config["groups"] == 5  # default

    def test_none_config_fallback(self):
        qg = QualityGate(config=None)
        assert qg.config["groups"] == 5  # default

    def test_partial_config(self):
        qg = QualityGate(config={"groups": 3})
        assert qg.config["groups"] == 3
        assert qg.config["min_periods"] == 30  # default

    def test_scorer_weight_isolation(self):
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(fp, {1: rp})
        s1 = FactorScorer(weights={"ic": 1.0, "ir": 0, "spread": 0, "stability": 0}).score(result)
        s2 = FactorScorer(weights={"ic": 0, "ir": 0, "spread": 1.0, "stability": 0}).score(result)
        assert s1.total_score != s2.total_score

    def test_monitor_threshold_isolation(self):
        ic = pd.Series(np.random.randn(400) * 0.1)
        m1 = FactorMonitor(alert_thresholds={"ic_decay_ratio": 0.1, "ic_baseline_window": 400})
        m2 = FactorMonitor(alert_thresholds={"ic_decay_ratio": 0.9, "ic_baseline_window": 400})
        a1 = m1.monitor_ic_decay("test", ic)
        a2 = m2.monitor_ic_decay("test", ic)
        # At different thresholds, alerts may differ
        assert not (a1 is None and a2 is not None) or (a1 is not None and a2 is None)

    def test_fdr_alpha_isolation(self):
        pvals = [0.01] * 5 + [0.5] * 5
        f1 = FDRController(config={"alpha": 0.01, "min_tests": 4})
        f2 = FDRController(config={"alpha": 0.10, "min_tests": 4})
        r1 = f1.correct_multiple_testing(pvals)
        r2 = f2.correct_multiple_testing(pvals)
        assert r1.num_rejected <= r2.num_rejected

    def test_overfitting_split_isolation(self):
        fp = _panel(200, 50, 42)
        rp = _panel(200, 50, 99)
        d1 = OverfittingDetector(config={"oos_split_ratio": 0.1})
        d2 = OverfittingDetector(config={"oos_split_ratio": 0.5})
        r1 = d1.detect_overfitting(fp, rp)
        r2 = d2.detect_overfitting(fp, rp)
        assert r1.performance_comparison.degradation != r2.performance_comparison.degradation


class TestStateManagement:
    def test_evaluator_config_propagation(self):
        ev = Evaluator(config={"quality_gate": {"groups": 3}, "lookback_window": 20})
        assert ev._quality_gate.config["groups"] == 3
        assert ev._monitor.lookback_window == 20

    def test_repeated_evaluation_independent(self):
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        qg = QualityGate(config={"min_periods": 10})
        r1 = qg.validate_factor(fp, {1: rp})
        r2 = qg.validate_factor(fp, {1: rp})
        assert r1.ic_analysis.ic_mean == r2.ic_analysis.ic_mean
        assert r1.score == r2.score

    def test_invalid_config_groups_zero(self):
        qg = QualityGate(config={"groups": 0})
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        result = qg.validate_factor(fp, {1: rp})
        # Should not crash; groups=0 likely triggers division by zero but should be handled
        assert result is not None

    def test_invalid_config_min_periods_negative(self):
        qg = QualityGate(config={"min_periods": -5})
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        result = qg.validate_factor(fp, {1: rp})
        assert result is not None


class TestRegistryState:
    def test_storage_path_isolation(self):
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            r1 = FactorRegistry(td1)
            r2 = FactorRegistry(td2)
            r1.register_factor("f1", _make_meta("f1"))
            assert r2.get_factor("f1") is None  # isolated

    def test_re_register_no_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            reg = FactorRegistry(td)
            m1 = _make_meta("f1")
            m2 = _make_meta("f1")
            m2.status = "production"
            assert reg.register_factor("f1", m1)
            assert not reg.register_factor("f1", m2)
            assert reg.get_factor("f1").status == "testing"

    def test_overwrite_works(self):
        with tempfile.TemporaryDirectory() as td:
            reg = FactorRegistry(td)
            m1 = _make_meta("f1")
            m2 = _make_meta("f1")
            m2.status = "production"
            assert reg.register_factor("f1", m1)
            assert reg.register_factor("f1", m2, overwrite=True)
            assert reg.get_factor("f1").status == "production"


class TestThreadSafety:
    def test_quality_gate_thread_safety(self):
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        qg = QualityGate(config={"min_periods": 10})

        results = [None, None]
        def eval_thread(idx):
            results[idx] = qg.validate_factor(fp, {1: rp})

        threads = [threading.Thread(target=eval_thread, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert results[0] is not None
        assert results[1] is not None
        assert results[0].ic_analysis.ic_mean == results[1].ic_analysis.ic_mean
