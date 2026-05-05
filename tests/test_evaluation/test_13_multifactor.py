"""Test multi-factor evaluation: interaction, correlation, redundancy, combined scoring."""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation import (
    Evaluator,
    FactorMonitor,
    FactorScorer,
    FDRController,
    QualityGate,
)


def _make_close_and_returns(n_dates=150, n_symbols=50, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    log_rets = np.random.randn(n_dates, n_symbols) * 0.02
    log_prices = np.cumsum(log_rets, axis=0)
    close = 100 * np.exp(log_prices)
    close = pd.DataFrame(close, index=dates, columns=symbols)
    fwd_1 = close.pct_change().shift(-1).iloc[:-1].dropna(how="all")
    returns = {1: fwd_1}
    return close, returns


def _make_factor(returns_dict, coefficient=1.0, noise_std=0.01, seed=123):
    fwd = returns_dict[1]
    rng = np.random.RandomState(seed)
    noise = rng.randn(*fwd.shape) * noise_std
    factor = coefficient * fwd.values + noise
    return pd.DataFrame(factor, index=fwd.index, columns=fwd.columns)


class TestMultiFactor:

    def test_identical_factors_same_score(self):
        _, returns = _make_close_and_returns()
        factor = _make_factor(returns, coefficient=1.0, noise_std=0.01, seed=100)
        qg = QualityGate(config={"min_periods": 10})
        r1 = qg.validate_factor(factor, returns, factor_name="factor_A")
        r2 = qg.validate_factor(factor, returns, factor_name="factor_B")
        assert r1.ic_analysis.ic_mean == r2.ic_analysis.ic_mean
        s1 = FactorScorer().score(r1, period=1, factor_name="factor_A")
        s2 = FactorScorer().score(r2, period=1, factor_name="factor_B")
        assert s1.total_score == s2.total_score

    def test_highly_correlated_factors_close_scores(self):
        _, returns = _make_close_and_returns()
        factor_A = _make_factor(returns, coefficient=1.0, noise_std=0.01, seed=100)
        factor_B = factor_A + np.random.RandomState(200).randn(*factor_A.shape) * 0.01
        qg = QualityGate(config={"min_periods": 10})
        r_A = qg.validate_factor(factor_A, returns, factor_name="A")
        r_B = qg.validate_factor(factor_B, returns, factor_name="B")
        assert abs(r_A.ic_analysis.ic_mean - r_B.ic_analysis.ic_mean) < 0.10
        s_A = FactorScorer().score(r_A, period=1, factor_name="A")
        s_B = FactorScorer().score(r_B, period=1, factor_name="B")
        assert abs(s_A.total_score - s_B.total_score) < 5

    def test_independent_factors_independent_scores(self):
        _, returns = _make_close_and_returns()
        factor_X = _make_factor(returns, coefficient=0.0, noise_std=1.0, seed=300)
        factor_Y = _make_factor(returns, coefficient=0.0, noise_std=1.0, seed=400)
        qg = QualityGate(config={"min_periods": 10})
        r_X = qg.validate_factor(factor_X, returns, factor_name="X")
        r_Y = qg.validate_factor(factor_Y, returns, factor_name="Y")
        s_X = FactorScorer().score(r_X, period=1, factor_name="X")
        s_Y = FactorScorer().score(r_Y, period=1, factor_name="Y")
        assert 0 <= s_X.total_score <= 100
        assert 0 <= s_Y.total_score <= 100

    def test_q_returns_consistency_across_calls(self):
        _, returns = _make_close_and_returns()
        factor = _make_factor(returns, coefficient=1.0, noise_std=0.01, seed=100)
        qg = QualityGate(config={"min_periods": 10})
        r1 = qg.validate_factor(factor, returns, factor_name="f")
        r2 = qg.validate_factor(factor, returns, factor_name="f")
        for k in [f"Q{i}" for i in range(1, 6)]:
            v1 = r1.group_analysis.q_returns.get(k)
            v2 = r2.group_analysis.q_returns.get(k)
            assert v1 == v2, f"{k}: {v1} != {v2}"
        assert r1.group_analysis.spread_return == r2.group_analysis.spread_return

    def test_score_batch_ordering(self):
        _, returns = _make_close_and_returns()
        strong_pos = _make_factor(returns, coefficient=3.0, noise_std=0.005, seed=500)
        weak_pos = _make_factor(returns, coefficient=0.5, noise_std=0.05, seed=501)
        neutral = _make_factor(returns, coefficient=0.0, noise_std=1.0, seed=502)
        weak_neg = _make_factor(returns, coefficient=-0.5, noise_std=0.05, seed=503)
        strong_neg = _make_factor(returns, coefficient=-3.0, noise_std=0.005, seed=504)
        qg = QualityGate(config={"min_periods": 10})
        results = {}
        for name, panel in [
            ("strong_pos", strong_pos),
            ("weak_pos", weak_pos),
            ("neutral", neutral),
            ("weak_neg", weak_neg),
            ("strong_neg", strong_neg),
        ]:
            results[name] = qg.validate_factor(panel, returns, factor_name=name)
        df = FactorScorer().score_batch(results, period=1)
        assert df.iloc[0]["factor_name"] in ("strong_pos", "strong_neg")
        scores = df["total_score"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_factor_direction_detection(self):
        _, returns = _make_close_and_returns()
        pos_factor = _make_factor(returns, coefficient=2.0, noise_std=0.01, seed=600)
        neg_factor = _make_factor(returns, coefficient=-2.0, noise_std=0.01, seed=601)
        qg = QualityGate(config={"min_periods": 10})
        r_pos = qg.validate_factor(pos_factor, returns, factor_name="pos")
        r_neg = qg.validate_factor(neg_factor, returns, factor_name="neg")
        assert r_pos.group_analysis.spread_return * r_neg.group_analysis.spread_return < 0
        assert abs(abs(r_pos.ic_analysis.ic_mean) - abs(r_neg.ic_analysis.ic_mean)) < 0.05

    def test_combined_factor_ic_average(self):
        _, returns = _make_close_and_returns()
        weak1 = _make_factor(returns, coefficient=0.5, noise_std=0.1, seed=700)
        weak2 = _make_factor(returns, coefficient=0.5, noise_std=0.1, seed=701)
        combined = (weak1 + weak2) / 2.0
        qg = QualityGate(config={"min_periods": 10})
        r1 = qg.validate_factor(weak1, returns, factor_name="weak1")
        r2 = qg.validate_factor(weak2, returns, factor_name="weak2")
        rc = qg.validate_factor(combined, returns, factor_name="combined")
        avg_ic = (r1.ic_analysis.ic_mean + r2.ic_analysis.ic_mean) / 2.0
        assert abs(rc.ic_analysis.ic_mean - avg_ic) < 0.05

    def test_fdr_correction_filters_noise(self):
        _, returns = _make_close_and_returns()
        qg = QualityGate(config={"min_periods": 10})
        strong = _make_factor(returns, coefficient=3.0, noise_std=0.005, seed=800)
        r_strong = qg.validate_factor(strong, returns, factor_name="strong")
        noise_results = []
        for i in range(20):
            noise = _make_factor(returns, coefficient=0.0, noise_std=1.0, seed=900 + i)
            r = qg.validate_factor(noise, returns, factor_name=f"noise_{i}")
            noise_results.append(r)
        all_results = [r_strong] + noise_results
        corrected = qg.apply_fdr_correction(all_results, alpha=0.05)
        passed = [r for r in corrected if r.status == "PASSED"]
        assert len(passed) >= 1

    def test_monitoring_report_three_factors(self):
        monitor = FactorMonitor()
        np.random.seed(1000)
        dates = pd.date_range("2024-01-01", periods=300, freq="D")
        factors_data = {}
        for i in range(3):
            ic_series = pd.Series(
                np.random.randn(300) * 0.02 + 0.05,
                index=dates,
            )
            factors_data[f"factor_{i}"] = {"ic_series": ic_series}
        report = monitor.generate_monitoring_report(factors_data)
        assert isinstance(report, pd.DataFrame)
        assert len(report) == 3

    def test_factor_ic_correlation_matrix(self):
        _, returns = _make_close_and_returns()
        qg = QualityGate(config={"min_periods": 10})
        ic_series_list = []
        names = []
        for i in range(3):
            f = _make_factor(returns, coefficient=2.0, noise_std=0.05, seed=1100 + i)
            r = qg.validate_factor(f, returns, factor_name=f"factor_{i}")
            ic_series_list.append(r.ic_analysis.rolling_ic)
            names.append(f"factor_{i}")
        ic_df = pd.concat(ic_series_list, axis=1)
        ic_df.columns = names
        corr = ic_df.corr()
        assert corr.shape == (3, 3)
        for i in range(3):
            assert abs(corr.iloc[i, i] - 1.0) < 1e-10
        for i in range(3):
            for j in range(3):
                assert abs(corr.iloc[i, j] - corr.iloc[j, i]) < 1e-10
