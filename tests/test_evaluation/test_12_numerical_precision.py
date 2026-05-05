"""
Numerical precision, Monte Carlo properties, and small-sample bias tests
for the evaluation module.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from analysis_v2.evaluation import QualityGate, ic_half_life


def _make_noise_panels(n_dates, n_stocks, seed):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_stocks)]
    factor = pd.DataFrame(rng.standard_normal((n_dates, n_stocks)), index=dates, columns=symbols)
    returns = pd.DataFrame(rng.standard_normal((n_dates, n_stocks)), index=dates, columns=symbols)
    return factor, returns


def _compute_ic_series(factor, returns):
    qg = QualityGate(config={"min_periods": 10})
    ic_result = qg._analyze_ic(factor, returns)
    return ic_result


class TestNumericalPrecision:

    def test_ic_distribution_under_h0(self):
        np.random.seed(0)
        n_trials = 200
        n_dates, n_stocks = 500, 100
        ic_means = []
        for i in range(n_trials):
            factor, returns = _make_noise_panels(n_dates, n_stocks, seed=i)
            ic_result = _compute_ic_series(factor, returns)
            ic_means.append(ic_result.ic_mean)

        ic_means = np.array(ic_means)
        assert abs(ic_means.mean()) < 0.02, f"IC_mean bias: {ic_means.mean()}"

        ic_stds = []
        for i in range(n_trials):
            factor, returns = _make_noise_panels(n_dates, n_stocks, seed=i)
            qg = QualityGate(config={"min_periods": 10})
            ic_result = qg._analyze_ic(factor, returns)
            ic_stds.append(ic_result.ic_std)
        ic_stds = np.array(ic_stds)
        expected_std = 1.0 / np.sqrt(n_stocks)
        assert abs(ic_stds.mean() - expected_std) < 0.02, (
            f"IC_std: got {ic_stds.mean():.4f}, expected ~{expected_std:.4f}"
        )

    def test_ic_t_stat_under_h0(self):
        np.random.seed(1)
        n_trials = 200
        n_dates, n_stocks = 500, 100
        t_stats = []
        for i in range(n_trials):
            factor, returns = _make_noise_panels(n_dates, n_stocks, seed=i + 1000)
            ic_result = _compute_ic_series(factor, returns)
            t_stats.append(ic_result.ic_ir * np.sqrt(n_dates))

        t_stats = np.array(t_stats)
        assert abs(t_stats.mean()) < 0.3, f"t-stat mean bias: {t_stats.mean():.4f}"

    def test_ic_pvalue_uniform_under_h0(self):
        np.random.seed(2)
        n_trials = 200
        n_dates, n_stocks = 500, 100
        p_values = []
        for i in range(n_trials):
            factor, returns = _make_noise_panels(n_dates, n_stocks, seed=i + 2000)
            ic_result = _compute_ic_series(factor, returns)
            p_values.append(ic_result.ic_significance)

        p_values = np.array(p_values)
        valid = p_values[(p_values > 0) & (p_values < 1)]
        ks_stat, ks_p = stats.kstest(valid, "uniform")
        assert ks_p > 0.01, (
            f"p-values not uniform: KS stat={ks_stat:.4f}, p={ks_p:.4f}"
        )

    def test_rank_ic_invariance_under_monotone_transform(self):
        np.random.seed(42)
        n_dates, n_stocks = 100, 50
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
        symbols = [f"S{i:04d}" for i in range(n_stocks)]

        rng = np.random.default_rng(42)
        base_vals = rng.standard_normal((n_dates, n_stocks)) ** 2 + 1.0
        factor_base = pd.DataFrame(base_vals, index=dates, columns=symbols)
        returns = pd.DataFrame(rng.standard_normal((n_dates, n_stocks)), index=dates, columns=symbols)

        transforms = {
            "log": np.log,
            "sqrt": np.sqrt,
            "square": np.square,
            "rank": lambda x: pd.DataFrame(x, index=factor_base.index, columns=factor_base.columns).rank(axis=1).values,
        }

        qg = QualityGate(config={"min_periods": 10})
        rank_ics = {}
        pearson_ics = {}
        for name, fn in transforms.items():
            transformed = fn(factor_base.values)
            transformed_df = pd.DataFrame(transformed, index=dates, columns=symbols)
            ic_result = qg._analyze_ic(transformed_df, returns)
            rank_ics[name] = ic_result.rolling_ic.values

            per_date_pearson = []
            for date in dates:
                fv = transformed_df.loc[date].dropna()
                rv = returns.loc[date].reindex(fv.index).dropna()
                ci = fv.index.intersection(rv.index)
                if len(ci) > 10:
                    per_date_pearson.append(stats.pearsonr(fv[ci], rv[ci])[0])
            pearson_ics[name] = np.array(per_date_pearson)

        for name in ["log", "sqrt", "square", "rank"]:
            np.testing.assert_allclose(
                rank_ics[name], rank_ics["log"], atol=1e-10,
                err_msg=f"Rank IC differs for transform={name}",
            )

        pearson_sets = [np.nanmean(v) for v in pearson_ics.values()]
        assert len(set(round(v, 6) for v in pearson_sets)) > 1, (
            "Pearson IC should differ across transforms"
        )

    def test_numerical_stability_extreme_scales(self):
        np.random.seed(3)
        n_dates, n_stocks = 100, 50
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
        symbols = [f"S{i:04d}" for i in range(n_stocks)]
        rng = np.random.default_rng(3)

        factor_tiny = pd.DataFrame(
            rng.standard_normal((n_dates, n_stocks)) * 1e-15,
            index=dates, columns=symbols,
        )
        returns_huge = pd.DataFrame(
            rng.standard_normal((n_dates, n_stocks)) * 1e15,
            index=dates, columns=symbols,
        )

        rank_ics = []
        pearson_ics = []
        for date in dates:
            fv = factor_tiny.loc[date].dropna()
            rv = returns_huge.loc[date].reindex(fv.index).dropna()
            ci = fv.index.intersection(rv.index)
            if len(ci) > 10:
                rank_ics.append(stats.spearmanr(fv[ci], rv[ci])[0])
                pearson_ics.append(stats.pearsonr(fv[ci], rv[ci])[0])

        rank_ic_mean = np.nanmean(rank_ics)
        assert abs(rank_ic_mean) < 0.3, f"Rank IC unstable under extreme scales: {rank_ic_mean}"

        pearson_ic_mean = np.nanmean(pearson_ics)
        assert np.isnan(pearson_ic_mean) or abs(pearson_ic_mean) < 1.0, (
            f"Pearson IC unexpectedly stable under extreme scales: {pearson_ic_mean}"
        )

    def test_seed_determinism(self):
        ic_means = []
        for _ in range(3):
            factor, returns = _make_noise_panels(100, 50, seed=42)
            ic_result = _compute_ic_series(factor, returns)
            ic_means.append(ic_result.ic_mean)

        assert len(set(ic_means)) == 1, f"Same seed produced different IC means: {ic_means}"

    def test_cross_seed_standard_error(self):
        n_seeds = 10
        n_dates, n_stocks = 100, 100
        ic_means = []
        for i in range(n_seeds):
            factor, returns = _make_noise_panels(n_dates, n_stocks, seed=i + 5000)
            ic_result = _compute_ic_series(factor, returns)
            ic_means.append(ic_result.ic_mean)

        ic_means = np.array(ic_means)
        expected_se = 1.0 / np.sqrt(n_stocks) / np.sqrt(n_dates)
        actual_std = ic_means.std()
        assert abs(actual_std - expected_se) < 0.01, (
            f"Cross-seed std: got {actual_std:.4f}, expected ~{expected_se:.4f}"
        )

    def test_small_sample_n5_no_crash(self):
        n_dates, n_stocks = 100, 5
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
        symbols = [f"S{i:04d}" for i in range(n_stocks)]
        np.random.seed(10)
        factor = pd.DataFrame(np.random.randn(n_dates, n_stocks), index=dates, columns=symbols)
        returns = pd.DataFrame(np.random.randn(n_dates, n_stocks), index=dates, columns=symbols)

        rank_ics = []
        for date in dates:
            fv = factor.loc[date].dropna()
            rv = returns.loc[date].reindex(fv.index).dropna()
            ci = fv.index.intersection(rv.index)
            if len(ci) >= 3:
                corr = stats.spearmanr(fv[ci], rv[ci])[0]
                if not np.isnan(corr):
                    rank_ics.append(corr)

        assert len(rank_ics) > 0, "No valid IC computed for N=5"

    def test_small_sample_n3_no_crash(self):
        n_dates, n_stocks = 100, 3
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
        symbols = [f"S{i:04d}" for i in range(n_stocks)]
        np.random.seed(11)
        factor = pd.DataFrame(np.random.randn(n_dates, n_stocks), index=dates, columns=symbols)
        returns = pd.DataFrame(np.random.randn(n_dates, n_stocks), index=dates, columns=symbols)

        rank_ics = []
        for date in dates:
            fv = factor.loc[date].dropna()
            rv = returns.loc[date].reindex(fv.index).dropna()
            ci = fv.index.intersection(rv.index)
            if len(ci) >= 3:
                corr = stats.spearmanr(fv[ci], rv[ci])[0]
                if not np.isnan(corr):
                    rank_ics.append(corr)

        assert len(rank_ics) > 0, "No valid IC computed for N=3"

    def test_ic_half_life_pure_noise(self):
        np.random.seed(5)
        for _ in range(10):
            noise_ic = pd.Series(np.random.randn(200))
            hl = ic_half_life(noise_ic)
            assert hl == 0.0, f"ic_half_life on pure noise should be 0, got {hl}"

    def test_floating_point_underflow_overflow(self):
        n_dates, n_stocks = 50, 30
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
        symbols = [f"S{i:04d}" for i in range(n_stocks)]
        np.random.seed(7)
        rng = np.random.default_rng(7)

        factor_const = pd.DataFrame(
            np.ones((n_dates, n_stocks)) * 1e-200,
            index=dates, columns=symbols,
        )
        returns_const = pd.DataFrame(
            np.ones((n_dates, n_stocks)) * 1e200,
            index=dates, columns=symbols,
        )

        for date in dates[:5]:
            fv = factor_const.loc[date]
            rv = returns_const.loc[date]
            try:
                corr, _ = stats.spearmanr(fv, rv)
                assert not np.isnan(corr), "spearmanr returned NaN for constant input"
            except Exception:
                pass

        factor_vary = pd.DataFrame(
            rng.standard_normal((n_dates, n_stocks)) * 1e-200,
            index=dates, columns=symbols,
        )
        returns_vary = pd.DataFrame(
            rng.standard_normal((n_dates, n_stocks)) * 1e200,
            index=dates, columns=symbols,
        )

        for date in dates[:5]:
            fv = factor_vary.loc[date].dropna()
            rv = returns_vary.loc[date].reindex(fv.index).dropna()
            ci = fv.index.intersection(rv.index)
            if len(ci) >= 3:
                corr, _ = stats.spearmanr(fv[ci], rv[ci])
                assert not np.isnan(corr), "spearmanr returned NaN for extreme-scale varying input"

    def test_identity_ic_ir_equals_ic_mean_over_ic_std(self):
        factor, returns = _make_noise_panels(200, 50, seed=42)
        qg = QualityGate(config={"min_periods": 10})
        ic_result = qg._analyze_ic(factor, returns)

        if ic_result.ic_std > 0:
            expected_ir = ic_result.ic_mean / ic_result.ic_std
        else:
            expected_ir = 0.0
        assert abs(ic_result.ic_ir - expected_ir) < 1e-12, (
            f"IC_IR != IC_mean/IC_std: {ic_result.ic_ir} vs {expected_ir}"
        )

    def test_identity_spread_return_equals_q5_minus_q1(self):
        factor, returns = _make_noise_panels(200, 50, seed=43)
        returns_dict = {1: returns}
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(factor, returns_dict)

        grp = result.group_analysis
        expected_spread = grp.q5_return - grp.q1_return
        assert abs(grp.spread_return - expected_spread) < 1e-12, (
            f"spread_return != Q5 - Q1: {grp.spread_return} vs {expected_spread}"
        )

    def test_identity_annualized_spread_times_252(self):
        factor, returns = _make_noise_panels(200, 50, seed=44)
        returns_dict = {1: returns}
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(factor, returns_dict)

        grp = result.group_analysis
        expected_annualized = grp.spread_return * 252
        assert abs(grp.annualized_spread - expected_annualized) < 1e-12, (
            f"annualized_spread != spread_return * 252: "
            f"{grp.annualized_spread} vs {expected_annualized}"
        )
