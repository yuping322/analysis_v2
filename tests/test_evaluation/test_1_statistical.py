"""
Statistical correctness tests for evaluation module.
Verifies that core statistical computations are mathematically correct
by comparing against known results and scipy ground truth.
"""

import numpy as np
import pandas as pd
from scipy import stats

from analysis_v2.evaluation import QualityGate, ic_half_life


class TestICCorrectness:
    """Tests 1-3: IC computation, half-life fitting, rank vs pearson."""

    def test_ic_matches_scipy_spearmanr(self):
        """Test 1: IC computed via _analyze_ic matches scipy.stats.spearmanr directly."""
        np.random.seed(42)
        n_dates, n_stocks = 100, 50
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
        symbols = [f"S{i:04d}" for i in range(n_stocks)]

        factor = pd.DataFrame(
            np.random.randn(n_dates, n_stocks), index=dates, columns=symbols
        )
        returns = pd.DataFrame(
            np.random.randn(n_dates, n_stocks), index=dates, columns=symbols
        )

        qg = QualityGate(config={"min_periods": 10})
        ic_result = qg._analyze_ic(factor, returns)

        direct_ic = []
        for date in dates:
            fv = factor.loc[date].dropna()
            rv = returns.loc[date].reindex(fv.index).dropna()
            common_idx = fv.index.intersection(rv.index)
            fv_c = fv[common_idx]
            rv_c = rv[common_idx]
            if len(fv_c) > 10:
                direct_ic.append(stats.spearmanr(fv_c, rv_c)[0])
            else:
                direct_ic.append(np.nan)

        direct_ic = pd.Series(direct_ic, index=dates).dropna()
        pd.testing.assert_series_equal(
            ic_result.rolling_ic, direct_ic, check_names=False
        )

    def test_ic_half_life_tau_estimates(self):
        """Test 2a: ic_half_life correctly estimates tau for exponential decay."""
        for true_tau in [5, 10, 20, 50]:
            t = np.arange(100)
            ic_values = 0.1 * np.exp(-t / true_tau)
            ic_series = pd.Series(ic_values)
            hl = ic_half_life(ic_series)
            assert true_tau * 0.8 <= hl <= true_tau * 1.2, (
                f"true_tau={true_tau}, estimated hl={hl} — outside ±20%"
            )

    def test_ic_half_life_with_noise(self):
        """Test 2b: ic_half_life stability under 5/10/20% noise (relative to amplitude)."""
        np.random.seed(123)
        true_tau = 20
        t = np.arange(100)
        amplitude = 0.1
        for noise_pct in [0.05, 0.1, 0.2]:
            ic_values = amplitude * np.exp(-t / true_tau)
            noise = np.random.randn(100) * noise_pct * amplitude
            ic_series = pd.Series(ic_values + noise)
            hl = ic_half_life(ic_series)
            assert true_tau * 0.5 <= hl <= true_tau * 1.5, (
                f"noise={noise_pct:.0%}, true_tau={true_tau}, hl={hl}"
            )

    def test_rank_ic_greater_than_pearson_ic(self):
        """Test 3: Rank IC > Pearson IC for monotonic data with outliers."""
        np.random.seed(42)
        n = 200
        forward_return = np.random.randn(n)
        noise = np.random.randn(n) * 0.01
        factor = forward_return + noise
        factor[0] = 100.0

        rank_ic = stats.spearmanr(factor, forward_return)[0]
        pearson_ic = np.corrcoef(factor, forward_return)[0, 1]

        assert rank_ic > 0.9, f"Rank IC should be near 1.0, got {rank_ic:.6f}"
        assert rank_ic > pearson_ic, (
            f"Expected rank_ic > pearson_ic, got {rank_ic:.6f} vs {pearson_ic:.6f}"
        )


class TestGroupReturnCorrectness:
    """Test 4: Manual group return math verification."""

    def test_group_returns_monotonicity_and_spread(self):
        """Test 4: 10 stocks × 3 days — verify Q1<Q5, spread, monotonicity=1.0.
        Note: need >= 10 stocks because code enforces len(f_row) >= groups*2.
        """
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        symbols = [f"S{i}" for i in range(10)]

        factor_data = np.array(
            [
                [10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
                [10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
                [10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
            ],
            dtype=float,
        )
        factor = pd.DataFrame(factor_data, index=dates, columns=symbols)

        returns_data = np.array(
            [
                [0.09, 0.07, 0.05, 0.03, 0.01, -0.01, -0.03, -0.05, -0.07, -0.09],
                [0.08, 0.06, 0.04, 0.02, 0.00, -0.02, -0.04, -0.06, -0.08, -0.10],
                [0.10, 0.08, 0.06, 0.04, 0.02, 0.00, -0.02, -0.04, -0.06, -0.08],
            ],
            dtype=float,
        )
        returns = pd.DataFrame(returns_data, index=dates, columns=symbols)

        qg = QualityGate(config={"min_periods": 2, "groups": 5})
        result = qg._analyze_group_returns(factor, returns)

        assert result.q1_return < result.q5_return, (
            f"Q1={result.q1_return:.6f} should be < Q5={result.q5_return:.6f}"
        )

        expected_spread = 0.16
        assert abs(result.spread_return - expected_spread) < 1e-10, (
            f"spread={result.spread_return:.10f}, expected={expected_spread}"
        )

        assert abs(result.monotonicity - 1.0) < 1e-10, (
            f"monotonicity={result.monotonicity}, expected 1.0"
        )


class TestICExpectation:
    """Test 5: IC expectation under independence."""

    def test_ic_mean_not_significant_when_independent(self):
        """Test 5: When factor & returns are independent, IC mean ≈ 0 (p > 0.05)."""
        np.random.seed(42)
        n_periods, n_stocks = 1000, 50

        ics = []
        for _ in range(n_periods):
            fv = np.random.randn(n_stocks)
            rv = np.random.randn(n_stocks)
            ics.append(stats.spearmanr(fv, rv)[0])

        ics = np.array(ics)
        _, p_value = stats.ttest_1samp(ics, 0)

        assert p_value > 0.05, (
            f"Expected p > 0.05 for independent data, got p={p_value:.6f}"
        )


class TestTStatCorrectness:
    """Test 6: t-statistic verification."""

    def test_spread_t_stat_matches_manual_ttest(self):
        """Test 6: spread_t_stat from _analyze_group_returns matches manual ttest_1samp."""
        np.random.seed(42)
        n_dates, n_stocks = 80, 50
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
        symbols = [f"S{i:04d}" for i in range(n_stocks)]

        factor = pd.DataFrame(
            np.random.randn(n_dates, n_stocks), index=dates, columns=symbols
        )
        noise = np.random.randn(n_dates, n_stocks) * 0.1
        returns = 0.5 * factor + noise

        qg = QualityGate(config={"min_periods": 30})
        result = qg._analyze_group_returns(factor, returns)

        groups = 5
        spread_series = []
        for date in factor.index:
            f_row = factor.loc[date].dropna()
            r_row = returns.loc[date].reindex(f_row.index).dropna()
            common_idx = f_row.index.intersection(r_row.index)
            f_row = f_row[common_idx]
            r_row = r_row[common_idx]
            if len(f_row) < groups * 2:
                continue
            ranked = f_row.rank(method="first")
            n = len(ranked)
            q1_idx = ranked.nsmallest(n // groups).index
            q5_idx = ranked.nlargest(n // groups).index
            spread_series.append(
                r_row.reindex(q5_idx).mean() - r_row.reindex(q1_idx).mean()
            )

        manual_t = stats.ttest_1samp(spread_series, 0)[0]

        assert abs(result.spread_t_stat - manual_t) < 1e-10, (
            f"spread_t_stat: code={result.spread_t_stat:.10f}, manual={manual_t:.10f}"
        )


class TestICDecayCorrectness:
    """Test 7: IC decay autocorrelation."""

    def test_ic_decay_matches_manual_autocorrelation(self):
        """Test 7: ic_decay from _analyze_ic matches manual autocorrelation mean."""
        np.random.seed(42)
        n_dates, n_stocks = 200, 50
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
        symbols = [f"S{i:04d}" for i in range(n_stocks)]

        factor = pd.DataFrame(
            np.random.randn(n_dates, n_stocks), index=dates, columns=symbols
        )
        returns = pd.DataFrame(
            np.random.randn(n_dates, n_stocks), index=dates, columns=symbols
        )

        qg = QualityGate(config={"min_periods": 30})
        ic_result = qg._analyze_ic(factor, returns)

        valid_ic = ic_result.rolling_ic
        lags = []
        for lag in range(1, min(5, len(valid_ic) // 2)):
            c = valid_ic.corr(valid_ic.shift(lag))
            lags.append(c)
        manual_decay = np.mean(lags) if lags else 0

        assert abs(ic_result.ic_decay - manual_decay) < 1e-10, (
            f"ic_decay mismatch: code={ic_result.ic_decay:.10f}, manual={manual_decay:.10f}"
        )


class TestSeasonalityCorrectness:
    """Test 8: Seasonality scoring."""

    def test_seasonality_high_with_monthly_pattern(self):
        """Test 8a: seasonality_score > 0 when factor has clear monthly pattern."""
        dates = pd.date_range("2020-01-01", periods=730, freq="D")
        month = dates.month
        symbols = [f"S{i:04d}" for i in range(20)]

        np.random.seed(42)
        base = np.random.randn(len(dates), 20) * 0.1
        seasonal_effect = np.where(
            (month == 1) | (month == 2),
            1.0,
            np.where((month >= 7) & (month <= 8), -1.0, 0.0),
        )
        factor_data = base + seasonal_effect[:, None] * 0.5
        factor = pd.DataFrame(factor_data, index=dates, columns=symbols)

        qg = QualityGate()
        score = qg._calculate_seasonality_score(factor)

        assert score > 0.1, f"Expected score > 0.1 for seasonal data, got {score:.6f}"

    def test_seasonality_low_with_uniform_data(self):
        """Test 8b: seasonality_score ≈ 0 when factor is uniform across months."""
        np.random.seed(42)
        dates = pd.date_range("2020-01-01", periods=730, freq="D")
        symbols = [f"S{i:04d}" for i in range(20)]

        factor_data = np.random.randn(len(dates), 20) * 0.1 + 0.5
        factor = pd.DataFrame(factor_data, index=dates, columns=symbols)

        qg = QualityGate()
        score = qg._calculate_seasonality_score(factor)

        assert score < 0.2, f"Expected score ≈ 0 for uniform data, got {score:.6f}"
