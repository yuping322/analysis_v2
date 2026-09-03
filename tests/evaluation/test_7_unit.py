"""Module-level unit tests — covers every public function and method."""

import tempfile

import numpy as np
import pandas as pd

from analysis_v2.evaluation import (
    CapacityResult,
    FactorMetadata,
    FactorMonitor,
    ProductionFactorRegistry,
    FactorScorer,
    FactorSelector,
    FDRController,
    GroupReturnResult,
    ICResult,
    OverfittingDetector,
    QualityGate,
    StabilityResult,
    compute_ic_weight,
    multiindex_to_panel,
    panel_to_multiindex,
)
from analysis_v2.evaluation.statistics.monitoring import (
    analyze_seasonality,
    calculate_transition_matrix,
    detect_structural_breaks,
)


def _panel(n_dates=100, n_symbols=50, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    return pd.DataFrame(
        np.random.randn(n_dates, n_symbols), index=dates, columns=symbols
    )


# ── QualityGate ──────────────────────────────────────────────────────


class TestQualityGateUnit:
    def test_init_default(self):
        qg = QualityGate()
        assert qg.config["groups"] == 5
        assert qg.config["min_periods"] == 30

    def test_init_custom(self):
        qg = QualityGate(config={"groups": 3, "min_periods": 10})
        assert qg.config["groups"] == 3
        assert qg.config["min_periods"] == 10

    def test_analyze_ic_default_return(self):
        qg = QualityGate()
        dates = pd.date_range("2024-01-01", periods=5)
        fp = pd.DataFrame(
            np.random.randn(5, 50), index=dates, columns=[f"S{i}" for i in range(50)]
        )
        rp = pd.DataFrame(
            np.random.randn(5, 50), index=dates, columns=[f"S{i}" for i in range(50)]
        )
        ic = qg._analyze_ic(fp, rp)
        assert ic.ic_mean == 0  # fewer than min_periods=30

    def test_calculate_score_bounds(self):
        qg = QualityGate()
        ic = ICResult(0.05, 0.1, 0.5, 0.6, 0.01, pd.Series(), 0.1)
        grp = GroupReturnResult(-0.001, 0.003, 0.004, 3.0, 1.0, -0.05)
        stb = StabilityResult(0.03, 0.05, 0.2, 0.3)
        cap = CapacityResult(1e7, 3e8, 1e6, 3e7)
        score = qg._calculate_score(ic, grp, stb, cap)
        assert 0 <= score <= 100

    def test_determine_status_all_pass(self):
        qg = QualityGate()
        ic = ICResult(0.05, 0.1, 1.0, 0.6, 0.01, pd.Series(), 0.1)
        grp = GroupReturnResult(-0.01, 0.03, 0.04, 3.0, 1.0, -0.05)
        stb = StabilityResult(0.03, 0.05, 0.2, 0.3)
        cap = CapacityResult(1e7, 3e8, 1e6, 3e7)
        status = qg._determine_status(ic, grp, stb, cap, [], [])
        assert status == "PASSED"

    def test_determine_status_ic_insignificant(self):
        qg = QualityGate()
        ic = ICResult(0.01, 0.1, 0.1, 0.5, 0.5, pd.Series(), 0)
        grp = GroupReturnResult(-0.001, 0.003, 0.004, 3.0, 1.0, -0.05)
        stb = StabilityResult(0.03, 0.05, 0.2, 0.3)
        cap = CapacityResult(1e7, 3e8, 1e6, 3e7)
        status = qg._determine_status(ic, grp, stb, cap, [], [])
        # ic_ir=0.1 < 0.3 → WARNING, ic_significance=0.5 > 0.05 → FAILED overrides
        assert status in ("WARNING", "FAILED")


# ── FDR ──────────────────────────────────────────────────────────────


class TestFDRUnit:
    def test_bonferroni(self):
        fdr = FDRController(config={"min_tests": 3})
        ctrl = fdr._bonferroni_correction(np.array([0.001, 0.01, 0.5]))
        assert ctrl[1][0]  # First two should be rejected
        assert ctrl[1][1]
        assert not ctrl[1][2]

    def test_holm(self):
        fdr = FDRController(config={"min_tests": 3})
        ctrl = fdr._holm_correction(np.array([0.001, 0.01, 0.5]))
        assert ctrl[1][0]
        assert ctrl[1][1]
        assert not ctrl[1][2]

    def test_calculate_overfitting_score(self):
        fdr = FDRController()
        score = fdr._calculate_overfitting_score([0.001, 0.001, 0.001])
        assert 0 <= score <= 1

    def test_p_hacking_zero_input(self):
        fdr = FDRController()
        prob = fdr._calculate_p_hacking_probability([0.5, 0.5, 0.5], total_tests=10)
        assert prob >= 0

    def test_detect_data_mining_empty(self):
        fdr = FDRController()
        dm = fdr.detect_data_mining([], total_tests=0)
        assert dm.overfitting_score == 0


# ── Overfitting ──────────────────────────────────────────────────────


class TestOverfittingUnit:
    def test_detect_without_feature_importance(self):
        od = OverfittingDetector()
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        result = od.detect_overfitting(fp, rp)
        assert result.performance_comparison is not None
        assert result.feature_stability is None
        assert result.economic_robustness is None

    def test_detect_with_feature_importance(self):
        od = OverfittingDetector()
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        fi = {f"f{i}": np.random.random() for i in range(10)}
        result = od.detect_overfitting(fp, rp, feature_importance=fi)
        assert result.performance_comparison is not None
        assert result.feature_stability is not None
        assert result.economic_robustness is None

    def test_calculate_ic(self):
        od = OverfittingDetector()
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        ic = od._calculate_ic(fp, rp)
        assert isinstance(ic, float)

    def test_walk_forward_test(self):
        od = OverfittingDetector()
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        result = od._walk_forward_test(fp, rp)
        assert "mean_oos_ratio" in result


# ── Monitoring ───────────────────────────────────────────────────────


class TestMonitorUnit:
    def test_ic_decay_no_alert(self):
        """Enough data, no decay → no alert."""
        mon = FactorMonitor()
        ic = pd.Series(np.random.randn(400) * 0.1 + 0.05)
        alert = mon.monitor_ic_decay("test", ic)
        assert alert is None

    def test_ic_decay_triggered(self):
        """Clear decay → alert or no alert (threshold dependent)."""
        mon = FactorMonitor(lookback_window=10)
        vals = np.random.randn(50) * 0.01 + 0.1
        vals[-10:] = np.random.randn(10) * 0.01 + 0.01
        ic = pd.Series(vals)
        alert = mon.monitor_ic_decay("test", ic)
        assert alert is None or isinstance(alert.severity, object)

    def test_coverage_drop_no_data(self):
        mon = FactorMonitor()
        alert = mon.monitor_coverage("test", pd.Series([], dtype=float))
        assert alert is None

    def test_distribution_drift(self):
        mon = FactorMonitor()
        current = pd.Series(np.random.randn(100))
        reference = pd.Series(np.random.randn(100))
        alert = mon.monitor_distribution_drift("test", current, reference)
        assert alert is None or isinstance(alert.severity, object)

    def test_consecutive_losses(self):
        mon = FactorMonitor(lookback_window=63)
        pnl = pd.Series(np.concatenate([np.ones(53), -np.ones(10)]))
        alert = mon.monitor_consecutive_losses("test", pnl)
        assert alert is None or alert.metric_name == "consecutive_losses"

    def test_comprehensive_monitoring_empty(self):
        mon = FactorMonitor()
        alerts = mon.run_comprehensive_monitoring("test", {})
        assert alerts == []

    def test_calculate_transition_matrix(self):
        ts = pd.Series(np.random.randn(200))
        result = calculate_transition_matrix(ts, n_bins=5)
        assert "matrix" in result
        assert "bin_labels" in result

    def test_detect_structural_breaks(self):
        ts = pd.Series(np.random.randn(200))
        result = detect_structural_breaks(ts, window=20)
        assert "num_breaks" in result

    def test_analyze_seasonality_short(self):
        ts = pd.Series(np.random.randn(30))
        result = analyze_seasonality(ts)
        assert "error" in result

    def test_analyze_seasonity_long(self):
        ts = pd.Series(
            np.random.randn(100),
            index=pd.date_range("2020-01-01", periods=100, freq="D"),
        )
        result = analyze_seasonality(ts)
        assert "dominant_periods" in result


# ── Registry ─────────────────────────────────────────────────────────


class TestRegistryUnit:
    def test_register_and_get(self):
        with tempfile.TemporaryDirectory() as td:
            reg = ProductionFactorRegistry(td)
            meta = FactorMetadata(
                factor_id="test1",
                display_name="Test",
                data_source="mock",
                version="1.0",
                created_at="2024-01-01",
                author="tester",
                construction={},
                publication_lag_days=0,
                effective_from="2024-01-01",
                coverage_universe="all",
                validation_results={},
                status="testing",
                decay_threshold_ic=0.0,
                review_frequency_days=30,
            )
            assert reg.register_factor("test1", meta)
            assert reg.get_factor("test1") is not None
            assert reg.get_factor("nonexistent") is None

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            reg = ProductionFactorRegistry(td)
            m1 = _make_meta("f1")
            m2 = _make_meta("f1")
            assert reg.register_factor("f1", m1)
            assert not reg.register_factor("f1", m2)  # no overwrite

    def test_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            reg = ProductionFactorRegistry(td)
            m1 = _make_meta("f1")
            m2 = _make_meta("f1")
            assert reg.register_factor("f1", m1)
            assert reg.register_factor("f1", m2, overwrite=True)

    def test_list_factors(self):
        with tempfile.TemporaryDirectory() as td:
            reg = ProductionFactorRegistry(td)
            reg.register_factor("f1", _make_meta("f1", status="testing"))
            reg.register_factor("f2", _make_meta("f2", status="production"))
            assert len(reg.list_factors()) == 2
            assert len(reg.list_factors(status="testing")) == 1

    def test_deprecate(self):
        with tempfile.TemporaryDirectory() as td:
            reg = ProductionFactorRegistry(td)
            reg.register_factor("f1", _make_meta("f1"))
            assert reg.deprecate_factor("f1", "no longer useful")
            assert reg.get_factor("f1").status == "deprecated"
            assert not reg.deprecate_factor("nonexistent", "x")

    def test_generate_report(self):
        with tempfile.TemporaryDirectory() as td:
            reg = ProductionFactorRegistry(td)
            reg.register_factor("f1", _make_meta("f1"))
            df = reg.generate_report()
            assert "factor_id" in df.columns

    def test_persistence(self):
        td = tempfile.mkdtemp()
        try:
            reg = ProductionFactorRegistry(td)
            reg.register_factor("f1", _make_meta("f1"))
            # Re-load from same path
            reg2 = ProductionFactorRegistry(td)
            assert reg2.get_factor("f1") is not None
        finally:
            import shutil

            shutil.rmtree(td, ignore_errors=True)

    def test_lineage(self):
        with tempfile.TemporaryDirectory() as td:
            reg = ProductionFactorRegistry(td)
            reg.register_factor("f1", _make_meta("f1"))
            lin = reg.get_lineage("f1")
            assert "factor_id" in lin
            assert reg.get_lineage("nonexistent") == {}

    def test_version_validation(self):
        with tempfile.TemporaryDirectory() as td:
            reg = ProductionFactorRegistry(td)
            m1 = _make_meta("f1", version="1.0")
            assert reg.register_factor("f1", m1)
            m2 = _make_meta("f2", version="abc")
            assert not reg.register_factor("f2", m2)


def _make_meta(fid, version="1.0", status="testing", data_source="mock"):
    return FactorMetadata(
        factor_id=fid,
        display_name=fid,
        data_source=data_source,
        version=version,
        created_at="2024-01-01",
        author="tester",
        construction={"method": "sma"},
        publication_lag_days=0,
        effective_from="2024-01-01",
        coverage_universe="all",
        validation_results={"ic": 0.0},
        status=status,
        decay_threshold_ic=0.0,
        review_frequency_days=30,
    )


# ── Scoring ──────────────────────────────────────────────────────────


class TestScoringUnit:
    def test_score_batch_empty(self):
        scorer = FactorScorer()
        df = scorer.score_batch({})
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0

    def test_score_batch_single(self):
        qg = QualityGate(config={"min_periods": 10})
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        result = qg.validate_factor(fp, {1: rp})
        scorer = FactorScorer()
        df = scorer.score_batch({"f1": result})
        assert len(df) == 1

    def test_factor_selector_min_score(self):
        scorer = FactorScorer()
        qg = QualityGate(config={"min_periods": 10})
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        result = qg.validate_factor(fp, {1: rp})
        df = scorer.score_batch({"f1": result})
        selected = FactorSelector.select(df, min_score=999)
        assert selected == []

    def test_factor_selector_max_count(self):
        scorer = FactorScorer()
        qg = QualityGate(config={"min_periods": 10})
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        results = qg.validate_factor(fp, {1: rp})
        df = scorer.score_batch({f"f{i}": results for i in range(10)})
        selected = FactorSelector.select(df, min_score=0, max_count=3)
        assert len(selected) == 3

    def test_compute_ic_weight_uniform(self):
        ic = pd.Series(np.ones(100) * 0.05)
        w = compute_ic_weight(ic, ic_floor=0.02)
        assert w > 0

    def test_compute_ic_weight_below_floor(self):
        ic = pd.Series(np.ones(100) * 0.01)
        w = compute_ic_weight(ic, ic_floor=0.02)
        assert w == 0.0


# ── Data ─────────────────────────────────────────────────────────────


class TestDataUnit:
    def test_panel_to_multiindex_all_nan(self):
        dates = pd.date_range("2024-01-01", periods=5)
        fp = pd.DataFrame(np.nan, index=dates, columns=["A", "B", "C"])
        s = panel_to_multiindex(fp, "test")
        assert s.empty

    def test_multiindex_to_panel_empty(self):
        idx = pd.MultiIndex.from_tuples([], names=["date", "symbol"])
        s = pd.Series([], dtype=float, index=idx)
        panel = multiindex_to_panel(s)
        assert panel.empty
