"""Tests for evaluation/quality_gate.py"""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation import QualityGate, ic_half_life, quantize_factor
from analysis_v2.evaluation.quality_gate import (
    compute_mean_returns_spread, factor_rank_autocorrelation, quantile_turnover,
)


class TestICHalfLife:
    def test_exponential_decay(self):
        t = np.arange(50)
        ic = pd.Series(np.exp(-t / 20))
        hl = ic_half_life(ic)
        assert 15 < hl < 30, f"Expected tau≈20, got {hl}"

    def test_short_series_returns_zero(self):
        ic = pd.Series(np.random.randn(10))
        assert ic_half_life(ic) == 0.0

    def test_flat_series_returns_zero(self):
        ic = pd.Series(np.ones(50) * 1e-6)
        assert ic_half_life(ic) == 0.0


class TestQuantizeFactor:
    def test_basic_quantiles(self):
        dates = pd.date_range("2024-01-01", periods=10)
        fp = pd.DataFrame(
            np.random.randn(10, 20), index=dates, columns=[f"S{i}" for i in range(20)]
        )
        q = quantize_factor(fp, quantiles=5)
        assert q.shape == fp.shape
        assert q.min().min() >= 1
        assert q.max().max() <= 5

    def test_fewer_stocks_than_quantiles(self):
        dates = pd.date_range("2024-01-01", periods=5)
        fp = pd.DataFrame(np.random.randn(5, 3), index=dates, columns=["A", "B", "C"])
        q = quantize_factor(fp, quantiles=5)
        assert q.isna().all().all()


class TestQuantileTurnover:
    def test_no_turnover(self):
        dates = pd.date_range("2024-01-01", periods=10)
        symbols = [f"S{i}" for i in range(5)]
        qf = pd.DataFrame(np.ones((10, 5)), index=dates, columns=symbols)
        to = quantile_turnover(qf, quantile=1)
        assert to.mean() == 0

    def test_complete_turnover(self):
        dates = pd.date_range("2024-01-01", periods=3)
        qf = pd.DataFrame(
            [[1, 1, 1, 2, 2], [2, 2, 2, 1, 1], [1, 1, 1, 2, 2]],
            index=dates,
            columns=[f"S{i}" for i in range(5)],
        )
        to = quantile_turnover(qf, quantile=1)
        assert not to.isna().all()
        assert (to > 0).any()


class TestFactorRankAutocorrelation:
    def test_perfect_autocorrelation(self):
        dates = pd.date_range("2024-01-01", periods=10)
        symbols = [f"S{i}" for i in range(5)]
        fp = pd.DataFrame(
            np.tile(np.arange(1, 6), (10, 1)), index=dates, columns=symbols
        )
        ac = factor_rank_autocorrelation(fp)
        assert ac.mean() > 0.9

    def test_reverse_autocorrelation(self):
        dates = pd.date_range("2024-01-01", periods=3)
        symbols = [f"S{i}" for i in range(5)]
        fp = pd.DataFrame(
            [np.arange(1, 6), np.arange(5, 0, -1), np.arange(1, 6)],
            index=dates,
            columns=symbols,
        )
        ac = factor_rank_autocorrelation(fp)
        assert not ac.isna().all()


class TestComputeMeanReturnsSpread:
    def test_basic_spread(self):
        mean_ret = pd.DataFrame(
            {"A": [0.001, 0.002, 0.003, 0.004, 0.005]},
            index=[1, 2, 3, 4, 5],
        )
        spread, _ = compute_mean_returns_spread(mean_ret, upper_quant=5, lower_quant=1)
        assert abs(spread["A"] - 0.004) < 1e-6

    def test_with_std_err(self):
        mean_ret = pd.DataFrame({"A": [0.001, 0.005]}, index=[1, 5])
        std_err = pd.DataFrame({"A": [0.001, 0.002]}, index=[1, 5])
        spread, joint_std = compute_mean_returns_spread(
            mean_ret, upper_quant=5, lower_quant=1, std_err=std_err
        )
        assert joint_std is not None
        assert not np.isnan(joint_std["A"])


class TestQualityGate:
    def test_strong_factor_high_ic(self, strong_factor_panel, returns_panel):
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(strong_factor_panel, returns_panel)
        assert result.ic_analysis.ic_mean > 0.3, f"Expected high IC, got {result.ic_analysis.ic_mean}"

    def test_negative_factor_negative_ic(self, negative_factor_panel, returns_panel):
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(negative_factor_panel, returns_panel)
        assert result.ic_analysis.ic_mean < -0.3, f"Expected negative IC, got {result.ic_analysis.ic_mean}"

    def test_random_factor_low_ic(self, random_factor_panel, returns_panel):
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(random_factor_panel, returns_panel)
        assert abs(result.ic_analysis.ic_mean) < 0.1, f"Expected near-zero IC, got {result.ic_analysis.ic_mean}"

    def test_group_returns_monotonic(self, strong_factor_panel, returns_panel):
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(strong_factor_panel, returns_panel)
        q_vals = [result.group_analysis.q_returns[f"Q{g}"] for g in range(1, 6)]
        assert result.group_analysis.monotonicity > 0.5, (
            f"Low monotonicity {result.group_analysis.monotonicity}, "
            f"Q_values={q_vals}"
        )

    def test_empty_data(self):
        qg = QualityGate()
        empty = pd.DataFrame()
        result = qg.validate_factor(empty, {1: empty})
        assert result.status in ("FAILED", "WARNING")

    def test_single_stock(self):
        dates = pd.date_range("2024-01-01", periods=50)
        fp = pd.DataFrame(np.random.randn(50, 1), index=dates, columns=["A"])
        rp = pd.DataFrame(np.random.randn(50, 1), index=dates, columns=["A"])
        qg = QualityGate()
        result = qg.validate_factor(fp, {1: rp})
        assert result.ic_analysis.ic_mean == 0

    def test_all_nan_factor(self):
        dates = pd.date_range("2024-01-01", periods=50)
        symbols = [f"S{i}" for i in range(20)]
        fp = pd.DataFrame(np.nan, index=dates, columns=symbols)
        rp = pd.DataFrame(np.random.randn(50, 20), index=dates, columns=symbols)
        qg = QualityGate()
        result = qg.validate_factor(fp, {1: rp})
        assert result.ic_analysis.ic_mean == 0

    def test_cumulative_returns_positive(self, strong_factor_panel, returns_panel):
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(strong_factor_panel, returns_panel)
        assert result.group_analysis.cumulative_returns is not None
        last_cum = result.group_analysis.cumulative_returns.iloc[-1]
        assert last_cum > 1.0, f"Expected cumulative > 1, got {last_cum}"

    def test_spread_t_stat_significant(self, strong_factor_panel, returns_panel):
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(strong_factor_panel, returns_panel)
        assert abs(result.group_analysis.spread_t_stat) > 2.0

    def test_fdr_correction(self, strong_factor_panel, returns_panel, random_factor_panel):
        qg = QualityGate(config={"min_periods": 10})
        good = qg.validate_factor(strong_factor_panel, returns_panel)
        bad = qg.validate_factor(random_factor_panel, returns_panel)
        corrected = qg.apply_fdr_correction([good, bad])
        assert len(corrected) == 2
        passed_count = sum(1 for r in corrected if r.status == "PASSED")
        assert passed_count < 2

    def test_coverage_ratio(self):
        dates = pd.date_range("2024-01-01", periods=30)
        symbols = [f"S{i}" for i in range(50)]
        fp = pd.DataFrame(np.random.randn(30, 50), index=dates, columns=symbols)
        fp.iloc[:10, :25] = np.nan
        rp = {1: pd.DataFrame(np.random.randn(30, 50), index=dates, columns=symbols)}
        qg = QualityGate(config={"min_periods": 5})
        result = qg.validate_factor(fp, rp)
        assert 0 < result.capacity_analysis.coverage_ratio <= 1

    def test_multiple_periods_ic(self):
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100)
        symbols = [f"S{i}" for i in range(50)]
        fp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        rp = {}
        for p in [1, 5, 10]:
            rp[p] = (
                pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
                .shift(-p)
                .dropna()
            )
        qg = QualityGate(config={"min_periods": 10, "periods": [1, 5, 10]})
        result = qg.validate_factor(fp, rp)
        assert len(result.ic_analysis.ic_by_period) > 0
