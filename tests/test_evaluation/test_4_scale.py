"""
大规模数据下的性能和稳定性测试
"""

import tempfile
import time
import warnings

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation import (
    Evaluator, FDRController, FactorMonitor, FactorScorer, QualityGate,
    build_factor_panel, build_returns_panel,
    create_summary_table, create_tear_sheet,
)


def _make_factor_panel(n_stocks, n_days, seed=42, has_signal=True):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2020-01-01", periods=n_days, freq="B")
    symbols = [f"STK{i:04d}" for i in range(n_stocks)]
    data = rng.randn(n_days, n_stocks)
    if has_signal:
        trend = np.linspace(-1, 1, n_stocks)
        noise = rng.randn(n_days, n_stocks) * 0.3
        data = trend[np.newaxis, :] + noise
    return pd.DataFrame(data, index=dates, columns=symbols)


def _make_close_panel(n_stocks, n_days, seed=0):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2020-01-01", periods=n_days + 20, freq="B")
    symbols = [f"STK{i:04d}" for i in range(n_stocks)]
    prices = 100 * np.exp(np.cumsum(rng.randn(len(dates), n_stocks) * 0.02, axis=0))
    return pd.DataFrame(prices, index=dates, columns=symbols)


class TestLargeScale:
    """大规模数据下 QualityGate / Evaluator 的性能与稳定性"""

    # ── 1. 500 stocks, 100 days ──────────────────────────────────────

    @pytest.mark.slow
    def test_500_stocks_100_days(self):
        n_stocks, n_days = 500, 100
        fp = _make_factor_panel(n_stocks, n_days, seed=1)
        close = _make_close_panel(n_stocks, n_days, seed=2)
        rp = build_returns_panel(close, periods=[1, 5, 10, 20])

        qg = QualityGate()

        t0 = time.time()
        result = qg.validate_factor(fp, rp, factor_name="scale_500")
        elapsed = time.time() - t0

        print(f"\n[test_500_stocks_100_days] elapsed={elapsed:.2f}s")
        assert elapsed < 30, f"Too slow: {elapsed:.2f}s >= 30s"
        assert result.ic_analysis is not None
        assert isinstance(result.ic_analysis.ic_mean, float)
        assert not np.isnan(result.ic_analysis.ic_mean), "IC_mean should be valid float"

    # ── 2. 1000 stocks, 60 days ──────────────────────────────────────

    @pytest.mark.slow
    def test_1000_stocks_60_days(self):
        n_stocks, n_days = 1000, 60
        fp = _make_factor_panel(n_stocks, n_days, seed=3)
        close = _make_close_panel(n_stocks, n_days, seed=4)
        rp = build_returns_panel(close, periods=[1])

        evaluator = Evaluator()

        t0 = time.time()
        result = evaluator.evaluate(fp, close, factor_name="scale_1000")
        elapsed = time.time() - t0

        print(f"\n[test_1000_stocks_60_days] elapsed={elapsed:.2f}s")
        assert result.quality_gate is not None
        ic = result.quality_gate.ic_analysis
        assert isinstance(ic.ic_mean, float)
        assert not np.isnan(ic.ic_mean)

    # ── 3. 5 years (~1250 trading days) ──────────────────────────────

    @pytest.mark.slow
    def test_5_years_50_stocks(self):
        n_stocks, n_days = 50, 1250
        fp = _make_factor_panel(n_stocks, n_days, seed=5)
        close = _make_close_panel(n_stocks, n_days, seed=6)
        rp = build_returns_panel(close, periods=[1])

        qg = QualityGate()

        t0 = time.time()
        result = qg.validate_factor(fp, rp, factor_name="5yr")
        elapsed = time.time() - t0

        print(f"\n[test_5_years_50_stocks] elapsed={elapsed:.2f}s")
        ic = result.ic_analysis
        common_dates = fp.index.intersection(rp[1].index)
        expected_len = min(1250, len(common_dates))
        actual_len = len(ic.rolling_ic)
        assert actual_len > 0, "IC series should not be empty"
        print(f"  IC series length={actual_len}, common_dates={len(common_dates)}")
        assert actual_len <= expected_len + 5

    # ── 4. Batch 50 factors ──────────────────────────────────────────

    @pytest.mark.slow
    def test_batch_50_factors(self):
        n_stocks, n_days = 200, 100
        close = _make_close_panel(n_stocks, n_days, seed=10)
        rp = build_returns_panel(close, periods=[1, 5])
        qg = QualityGate()

        factor_panels = {}
        for i in range(50):
            fp = _make_factor_panel(n_stocks, n_days, seed=100 + i)
            factor_panels[f"factor_{i:03d}"] = fp

        t0 = time.time()
        qg_results = {}
        for name, fp in factor_panels.items():
            qg_results[name] = qg.validate_factor(fp, rp, factor_name=name)
        elapsed = time.time() - t0

        print(f"\n[test_batch_50_factors] elapsed={elapsed:.2f}s")
        names_with_none = [n for n, r in qg_results.items() if r is None]
        assert len(names_with_none) == 0, f"None results: {names_with_none}"

        scorer = FactorScorer()
        t1 = time.time()
        ranking = scorer.score_batch(qg_results, period=5)
        elapsed_score = time.time() - t1

        print(f"  score_batch elapsed={elapsed_score:.2f}s, rows={len(ranking)}")
        assert len(ranking) == 50, f"Expected 50 rows, got {len(ranking)}"

    # ── 5. Batch 100 factors ─────────────────────────────────────────

    @pytest.mark.slow
    def test_batch_100_factors(self):
        n_stocks, n_days = 200, 60
        close = _make_close_panel(n_stocks, n_days, seed=20)
        rp = build_returns_panel(close, periods=[1, 5])
        qg = QualityGate()

        factor_panels = {}
        for i in range(100):
            fp = _make_factor_panel(n_stocks, n_days, seed=200 + i)
            factor_panels[f"f_{i:03d}"] = fp

        t0 = time.time()
        qg_results = {}
        for name, fp in factor_panels.items():
            qg_results[name] = qg.validate_factor(fp, rp, factor_name=name)
        elapsed = time.time() - t0

        print(f"\n[test_batch_100_factors] elapsed={elapsed:.2f}s")
        names_with_none = [n for n, r in qg_results.items() if r is None]
        assert len(names_with_none) == 0

        scorer = FactorScorer()
        ranking = scorer.score_batch(qg_results, period=5)
        assert len(ranking) == 100

    # ── 6. FactorMonitor 50 factors ──────────────────────────────────

    @pytest.mark.slow
    def test_monitor_50_factors(self):
        n_points = 252
        monitor = FactorMonitor()

        factors_data = {}
        for i in range(50):
            rng = np.random.RandomState(1000 + i)
            ic_series = pd.Series(
                rng.randn(n_points) * 0.05 + 0.02,
                index=pd.date_range("2022-01-01", periods=n_points, freq="B"),
            )
            coverage_series = pd.Series(
                np.clip(rng.randn(n_points) * 0.05 + 0.95, 0.7, 1.0),
                index=ic_series.index,
            )
            factors_data[f"factor_{i:03d}"] = {
                "ic_series": ic_series,
                "coverage_series": coverage_series,
            }

        t0 = time.time()
        report = monitor.generate_monitoring_report(factors_data)
        elapsed = time.time() - t0

        print(f"\n[test_monitor_50_factors] elapsed={elapsed:.2f}s")
        assert isinstance(report, pd.DataFrame)
        assert len(report) == 50, f"Expected 50 rows, got {len(report)}"

    # ── 7. Large memory / time (1000 stocks × 500 days × 50 factors) ─

    @pytest.mark.slow
    def test_large_throughput(self):
        n_stocks, n_days = 1000, 100
        n_factors = 10

        close = _make_close_panel(n_stocks, n_days, seed=30)
        rp = build_returns_panel(close, periods=[1])
        qg = QualityGate()

        t0 = time.time()
        for i in range(n_factors):
            fp = _make_factor_panel(n_stocks, n_days, seed=300 + i)
            qg.validate_factor(fp, rp, factor_name=f"f_{i:03d}")
        elapsed = time.time() - t0

        print(f"\n[test_large_throughput] {n_factors} factors, "
              f"{n_stocks} stocks × {n_days} days, elapsed={elapsed:.2f}s")
        assert elapsed < 120, f"Too slow: {elapsed:.2f}s"

    # ── 8. FDRController 200 p-values ────────────────────────────────

    @pytest.mark.slow
    def test_fdr_200_pvalues(self):
        rng = np.random.RandomState(42)
        pvalues = []
        for _ in range(200):
            if rng.rand() < 0.1:
                pvalues.append(rng.uniform(0.001, 0.04))
            else:
                pvalues.append(rng.uniform(0.1, 0.9))
        rng.shuffle(pvalues)

        ctrl = FDRController(config={"alpha": 0.05})

        uncorrected_rejected = sum(p < 0.05 for p in pvalues)

        t0 = time.time()
        result = ctrl.correct_multiple_testing(pvalues, method="benjamini_hochberg")
        elapsed = time.time() - t0

        print(f"\n[test_fdr_200_pvalues] elapsed={elapsed:.4f}s, "
              f"uncorrected_rejected={uncorrected_rejected}, "
              f"corrected_rejected={result.num_rejected}")
        assert elapsed < 5, f"Too slow: {elapsed:.2f}s"
        assert result.num_rejected <= uncorrected_rejected, (
            f"Corrected rejected ({result.num_rejected}) > "
            f"uncorrected ({uncorrected_rejected})"
        )

    # ── 9. Reporting - summary table + tear sheet ────────────────────

    @pytest.mark.slow
    def test_reporting_large(self):
        n_stocks, n_days = 200, 100
        fp = _make_factor_panel(n_stocks, n_days, seed=50)
        close = _make_close_panel(n_stocks, n_days, seed=51)
        rp = build_returns_panel(close, periods=[1, 5, 10, 20])

        qg = QualityGate()
        result = qg.validate_factor(fp, rp, factor_name="report_test")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            summary = create_summary_table(result)
            assert isinstance(summary, pd.DataFrame)
            assert len(summary) == 1

            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                fig = create_tear_sheet(result, save_path=tmp.name)
                assert fig is not None
                print(f"\n[test_reporting_large] tear sheet saved to {tmp.name}")

    # ── 10. Deterministic repeatability ────────────────────────────────

    @pytest.mark.slow
    def test_deterministic_ic(self):
        n_stocks, n_days = 200, 100
        close = _make_close_panel(n_stocks, n_days, seed=60)
        rp = build_returns_panel(close, periods=[1])

        fp = _make_factor_panel(n_stocks, n_days, seed=500)
        ic_means = []
        for _ in range(3):
            qg = QualityGate()
            result = qg.validate_factor(fp, rp, factor_name="det")
            ic_means.append(result.ic_analysis.ic_mean)

        print(f"\n[test_deterministic_ic] ic_means={ic_means}")
        assert ic_means[0] == ic_means[1] == ic_means[2], (
            f"IC means should be identical across runs: {ic_means}"
        )
