"""Regression tests: determinism, consistency, and cross-module data consistency."""

import json
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation import (
    AlertSeverity, FactorMetadata, FactorMonitor, FactorRegistry,
    FactorScorer, MonitoringAlert, QualityGate,
    create_summary_table, plot_ic_timeseries,
)


# ── Helpers ──────────────────────────────────────────────────────────────

def make_factor_panel(n_dates=100, n_symbols=50, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    return pd.DataFrame(np.random.randn(n_dates, n_symbols), index=dates, columns=symbols)


def make_returns_panel(n_dates=100, n_symbols=50, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    data = np.random.randn(n_dates, n_symbols) * 0.02
    return pd.DataFrame(data, index=dates, columns=symbols)


def make_returns_panel_dict(n_dates=100, n_symbols=50, seed=42, periods=(1, 5, 10, 20)):
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    rp = {}
    for p in sorted(periods):
        valid = n_dates - p
        if valid < 10:
            continue
        sub_dates = dates[:valid]
        rp[p] = pd.DataFrame(np.random.randn(valid, n_symbols) * 0.02,
                             index=sub_dates, columns=symbols)
    return rp


def evaluate(factor_panel, returns_panel, config=None):
    cfg = {"min_periods": 5, "periods": [1]}
    if config:
        cfg.update(config)
    qg = QualityGate(config=cfg)
    result = qg.validate_factor(factor_panel, returns_panel)
    score = FactorScorer().score(result, period=1)
    return result, score


# ── Test Class ───────────────────────────────────────────────────────────

class TestRegression:

    # ─── 1. Deterministic (same seed → same result) ──────────────────────

    def test_deterministic_same_seed(self):
        fp = make_factor_panel(100, 50, seed=42)
        rp = {1: make_returns_panel(100, 50, seed=42)}
        qg = QualityGate(config={"min_periods": 5})
        r1 = qg.validate_factor(fp, rp)
        r2 = qg.validate_factor(fp, rp)
        assert abs(r1.ic_analysis.ic_mean - r2.ic_analysis.ic_mean) < 1e-10
        assert abs(r1.ic_analysis.ic_ir - r2.ic_analysis.ic_ir) < 1e-10
        assert abs(r1.group_analysis.spread_return - r2.group_analysis.spread_return) < 1e-10
        assert abs(r1.score - r2.score) < 1e-10

    # ─── 2. Different seeds → near-zero for noise factors ────────────────

    def test_noise_factor_near_zero_ic(self):
        qg = QualityGate(config={"min_periods": 5})
        ic_means = []
        ic_irs = []
        for seed in range(12345, 12350):
            fp = make_factor_panel(100, 50, seed=seed)
            rp = make_returns_panel(100, 50, seed=seed + 1000)
            r = qg.validate_factor(fp, {1: rp})
            ic_means.append(r.ic_analysis.ic_mean)
            ic_irs.append(r.ic_analysis.ic_ir)
        avg_ic = np.mean(ic_means)
        avg_ir = np.mean(ic_irs)
        assert abs(avg_ic) < 0.05, f"avg_ic={avg_ic}"
        assert abs(avg_ir) < 0.5, f"avg_ic_ir={avg_ir}"

    # ─── 3. Input order independence ─────────────────────────────────────

    def test_input_order_independence(self):
        fp = make_factor_panel(100, 50, seed=42)
        rp = make_returns_panel(100, 50, seed=42)
        rp_dict = {1: rp}
        qg = QualityGate(config={"min_periods": 5})
        r_orig = qg.validate_factor(fp, rp_dict)

        symbols = fp.columns.tolist()
        dates = fp.index.tolist()
        np.random.seed(999)
        shuffled_cols = [symbols[i] for i in np.random.permutation(len(symbols))]
        np.random.seed(888)
        shuffled_rows = [dates[i] for i in np.random.permutation(len(dates))]
        fp_shuffled = fp.loc[shuffled_rows, shuffled_cols]
        rp_shuffled = rp.loc[shuffled_rows, shuffled_cols]

        r_shuf = qg.validate_factor(fp_shuffled, {1: rp_shuffled})

        assert abs(r_orig.ic_analysis.ic_mean - r_shuf.ic_analysis.ic_mean) < 1e-10
        assert abs(r_orig.ic_analysis.ic_ir - r_shuf.ic_analysis.ic_ir) < 1e-10
        assert abs(r_orig.group_analysis.spread_return - r_shuf.group_analysis.spread_return) < 1e-10

    # ─── 4. Subset consistency ──────────────────────────────────────────

    def test_subset_consistency(self):
        fp = make_factor_panel(100, 100, seed=42)
        rp = make_returns_panel(100, 100, seed=42)
        rp_dict = {1: rp}
        qg = QualityGate(config={"min_periods": 5})

        r_all = qg.validate_factor(fp, rp_dict)
        ic_all = r_all.ic_analysis.ic_mean

        half = 50
        cols = fp.columns.tolist()
        fp_front = fp[cols[:half]]
        fp_back = fp[cols[half:]]
        rp_front = rp[cols[:half]]
        rp_back = rp[cols[half:]]

        r_front = qg.validate_factor(fp_front, {1: rp_front})
        r_back = qg.validate_factor(fp_back, {1: rp_back})
        ic_avg_half = (r_front.ic_analysis.ic_mean + r_back.ic_analysis.ic_mean) / 2

        assert abs(ic_all - ic_avg_half) < 0.01, (
            f"ic_all={ic_all}, avg_half={ic_avg_half}"
        )

    # ─── 5. Score calculation consistency ───────────────────────────────

    def test_score_calculation_consistency(self):
        fp = make_factor_panel(100, 50, seed=42)
        rp = make_returns_panel(100, 50, seed=42)
        qg = QualityGate(config={"min_periods": 5})
        result = qg.validate_factor(fp, {1: rp})
        scorer = FactorScorer()
        s1 = scorer.score(result, period=1, factor_name="test")
        s2 = scorer.score(result, period=1, factor_name="test")
        assert abs(s1.total_score - s2.total_score) < 1e-10
        assert s1.grade == s2.grade
        for k in s1.dimension_scores:
            assert abs(s1.dimension_scores[k] - s2.dimension_scores[k]) < 1e-10

    # ─── 6. Batch scoring stability ────────────────────────────────────

    def test_batch_scoring_stability(self):
        qg = QualityGate(config={"min_periods": 5})
        results = {}
        for i, seed in enumerate(range(100, 105)):
            fp = make_factor_panel(100, 50, seed=seed)
            rp = make_returns_panel(100, 50, seed=seed + 1000)
            results[f"factor_{i}"] = qg.validate_factor(fp, {1: rp})
        scorer = FactorScorer()
        df1 = scorer.score_batch(results)
        df2 = scorer.score_batch(results)
        pd.testing.assert_frame_equal(df1, df2)

    # ─── 7. Reporting determinism ──────────────────────────────────────

    def test_create_summary_table_determinism(self):
        fp = make_factor_panel(100, 50, seed=42)
        rp = make_returns_panel(100, 50, seed=42)
        qg = QualityGate(config={"min_periods": 5})
        result = qg.validate_factor(fp, {1: rp})
        t1 = create_summary_table(result)
        t2 = create_summary_table(result)
        pd.testing.assert_frame_equal(t1, t2)

    def test_plot_ic_timeseries_determinism(self):
        import matplotlib.pyplot as plt
        ic_series = pd.Series(np.random.randn(100), index=pd.date_range("2024-01-01", periods=100))
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        ax1 = plot_ic_timeseries(ic_series, ax=axes[0])
        ax2 = plot_ic_timeseries(ic_series, ax=axes[1])
        assert ax1.get_title() == ax2.get_title()
        assert ax1.get_ylabel() == ax2.get_ylabel()
        plt.close(fig)

    # ─── 8. Turnover ratio consistency ─────────────────────────────────

    def test_turnover_high_vs_zero(self):
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(20)]
        np.random.seed(42)
        panel_a = pd.DataFrame(
            np.random.randn(100, 20), index=dates, columns=symbols
        )
        panel_b = pd.DataFrame(
            np.tile(np.random.randn(20), (100, 1)), index=dates, columns=symbols
        )

        qg = QualityGate(config={"min_periods": 5})
        stab_a = qg._calculate_turnover_ratio(panel_a)
        stab_b = qg._calculate_turnover_ratio(panel_b)
        assert stab_a > stab_b, f"A={stab_a}, B={stab_b}"
        assert stab_b == 0.0, f"Expected 0, got {stab_b}"

    # ─── 9. Coverage ratio consistency ─────────────────────────────────

    def test_coverage_ratio_values(self):
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        panel_half = pd.DataFrame(np.random.randn(30, 50), index=dates, columns=symbols)
        panel_half.iloc[:, :25] = np.nan

        panel_all = pd.DataFrame(np.random.randn(30, 50), index=dates, columns=symbols)
        panel_none = pd.DataFrame(np.nan, index=dates, columns=symbols)

        rp = pd.DataFrame(np.random.randn(30, 50), index=dates, columns=symbols)
        qg = QualityGate(config={"min_periods": 5})

        cap_half = qg._analyze_capacity(panel_half)
        cap_all = qg._analyze_capacity(panel_all)
        cap_none = qg._analyze_capacity(panel_none)

        assert abs(cap_half.coverage_ratio - 0.5) < 0.01, f"half={cap_half.coverage_ratio}"
        assert abs(cap_all.coverage_ratio - 1.0) < 0.01, f"all={cap_all.coverage_ratio}"
        assert cap_none.coverage_ratio == 0.0, f"none={cap_none.coverage_ratio}"

    # ─── 10. IC_by_period monotonic decay ──────────────────────────────

    def test_ic_monotonic_decay(self):
        import math
        dates = pd.date_range("2024-01-01", periods=200, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        np.random.seed(42)
        factor = np.random.randn(200, 50)
        fp = pd.DataFrame(factor, index=dates, columns=symbols)
        rp = {}
        for p in [1, 5, 10, 20]:
            valid = 200 - p
            sub_dates = dates[:valid]
            noise = np.random.randn(valid, 50) * 0.02
            decay = math.exp(-p / 8)
            signal = decay * factor[:valid] / np.std(factor[:valid]) * 0.08
            fwd = signal + noise
            rp[p] = pd.DataFrame(fwd, index=sub_dates, columns=symbols)

        qg = QualityGate(config={"min_periods": 10, "periods": [1, 5, 10, 20]})
        result = qg.validate_factor(fp, rp)
        ic_by_p = result.ic_analysis.ic_by_period
        periods_sorted = sorted(ic_by_p.keys())
        for i in range(len(periods_sorted) - 1):
            assert ic_by_p[periods_sorted[i]] >= ic_by_p[periods_sorted[i + 1]], (
                f"IC not monotonic: {ic_by_p}"
            )

    # ─── 11. Factor registry persistence ───────────────────────────────

    def test_factor_registry_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = Path(tmpdir) / "registry"
            registry = FactorRegistry(storage_path=storage)

            def _make_meta(factor_id, display_name, ic_mean):
                return FactorMetadata(
                    factor_id=factor_id,
                    display_name=display_name,
                    data_source="test",
                    version="1.0.0",
                    created_at="2024-01-01",
                    author="tester",
                    construction={"method": "zscore"},
                    publication_lag_days=1,
                    effective_from="2024-01-01",
                    coverage_universe="all",
                    validation_results={"rank_ic_mean": ic_mean},
                    status="active",
                    decay_threshold_ic=0.1,
                    review_frequency_days=30,
                )
            r1 = registry.register_factor("factor_1", _make_meta("factor_1", "Test Factor 1", 0.05))
            assert r1
            r2 = registry.register_factor("factor_2", _make_meta("factor_2", "Test Factor 2", 0.06))
            assert r2
            registry.register_factor("factor_3", _make_meta("factor_3", "Test Factor 3", 0.08))

            factors = registry.list_factors()
            assert len(factors) == 3

            fetched = registry.get_factor("factor_1")
            assert fetched is not None
            assert fetched.display_name == "Test Factor 1"

            json_files = list(storage.glob("*.json"))
            assert len(json_files) == 3

            registry2 = FactorRegistry(storage_path=storage)
            factors2 = registry2.list_factors()
            assert len(factors2) == 3
            fetched2 = registry2.get_factor("factor_1")
            assert fetched2 is not None
            assert fetched2.display_name == "Test Factor 1"

    # ─── 12. Monitoring alert consistency ──────────────────────────────

    def test_monitor_ic_decay_consistency(self):
        dates = pd.date_range("2024-01-01", periods=500, freq="D")
        ic_normal = pd.Series(
            np.random.randn(500) * 0.02 + 0.03, index=dates
        )
        monitor = FactorMonitor(
            alert_thresholds={
                "ic_decay_ratio": 0.5,
                "ic_baseline_window": 252,
                "coverage_drop_threshold": 0.1,
                "turnover_spike_threshold": 2.0,
                "distribution_drift_pvalue": 0.05,
                "max_consecutive_losses": 10,
            },
            lookback_window=63,
        )

        alert1 = monitor.monitor_ic_decay("test_factor", ic_normal)
        alert2 = monitor.monitor_ic_decay("test_factor", ic_normal)

        assert (alert1 is None and alert2 is None) or (
            alert1 is not None and alert2 is not None
            and alert1.severity == alert2.severity
            and alert1.current_value == alert2.current_value
        )
