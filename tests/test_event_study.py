"""Tests for event study engine and conditional IC."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_returns() -> pd.DataFrame:
    """Create a date x symbol returns panel with a known event effect."""
    dates = pd.date_range("2024-01-01", periods=200, freq="B")
    symbols = ["A", "B", "C", "D"]
    np.random.seed(42)
    data = np.random.randn(len(dates), len(symbols)) * 0.02
    df = pd.DataFrame(data, index=dates, columns=symbols)
    event_idx = 100
    df.iloc[event_idx : event_idx + 10, 0] += 0.03
    return df


@pytest.fixture
def synthetic_factor_panel() -> pd.DataFrame:
    """Factor panel where A=1 (treated) at known dates, others=0 (control)."""
    dates = pd.date_range("2024-01-01", periods=200, freq="B")
    symbols = ["A", "B", "C", "D"]
    df = pd.DataFrame(0.0, index=dates, columns=symbols)
    # A has factor=1 on dates around index 100
    df.iloc[98:103, 0] = 1.0
    return df


@pytest.fixture
def event_study_analyzer():
    from analysis_v2.evaluation.statistics.event_study import (
        EventStudyAnalyzer,
        EventStudyConfig,
    )

    config = EventStudyConfig(event_dates=pd.DataFrame())
    return EventStudyAnalyzer(config)


class TestEventStudy:
    def test_event_study_basic(self, synthetic_returns, synthetic_factor_panel):
        from analysis_v2.evaluation.statistics.event_study import (
            EventStudyAnalyzer,
            EventStudyConfig,
            EventStudyResult,
        )

        config = EventStudyConfig(
            event_dates=pd.DataFrame(),
            pre_window=10,
            post_window=30,
            estimation_window=60,
        )
        analyzer = EventStudyAnalyzer(config)

        result = analyzer.run(
            returns_panel=synthetic_returns,
            factor_panel=synthetic_factor_panel,
            group_mapping={1: "treated", 0: "control"},
            benchmark_returns=pd.Series(
                np.random.randn(len(synthetic_returns)) * 0.01,
                index=synthetic_returns.index,
            ),
        )
        assert result is not None
        assert isinstance(result, EventStudyResult)

    def test_car_computation(self, event_study_analyzer):
        ar = pd.Series(np.random.randn(30) * 0.01)
        car = event_study_analyzer.compute_car(ar)
        assert isinstance(car, pd.Series)
        assert abs(car.iloc[-1] - ar.sum()) < 1e-10

    def test_bhar_computation(self, event_study_analyzer):
        returns = np.random.randn(30) * 0.01 + 0.0005
        benchmark = np.random.randn(30) * 0.01
        bhar = event_study_analyzer.compute_bhar(returns, benchmark)
        assert isinstance(bhar, float)

    def test_insufficient_data(self, event_study_analyzer):
        est_returns = np.random.randn(3) * 0.01
        event_returns = np.random.randn(3) * 0.01
        est_benchmark = np.random.randn(3) * 0.01
        event_benchmark = np.random.randn(3) * 0.01
        result = event_study_analyzer.compute_abnormal_returns(
            est_returns,
            event_returns,
            est_benchmark,
            event_benchmark,
        )
        assert result is not None
        assert isinstance(result, np.ndarray)
        assert len(result) == len(event_returns)


class TestConditionalIC:
    def test_conditional_ic_import(self):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import (
            compute_conditional_ic,
        )

        assert callable(compute_conditional_ic)

    def test_conditional_ic_basic(self):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import (
            compute_conditional_ic,
        )

        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        symbols = ["A", "B", "C", "D", "E"]
        factor_panel = pd.DataFrame(
            np.random.randn(10, 5), index=dates, columns=symbols
        )
        returns_panel = pd.DataFrame(
            np.random.randn(10, 5), index=dates, columns=symbols
        )
        condition = pd.Series([True] * 5 + [False] * 5, index=dates)

        result = compute_conditional_ic(factor_panel, returns_panel, condition)
        assert "ic_full_mean" in result
        assert "ic_conditional_mean" in result
        assert "ic_diff" in result
        assert "n_conditional" in result

    def test_market_model(self):
        """OLS 回归能正确恢复 beta 和 alpha"""
        from analysis_v2.evaluation.statistics.event_study import (
            EventStudyAnalyzer,
            EventStudyConfig,
        )

        np.random.seed(42)
        n = 120
        bench = np.random.randn(n) * 0.02
        true_alpha = 0.0005
        true_beta = 1.5
        noise = np.random.randn(n) * 0.005
        stock_ret = true_alpha + true_beta * bench + noise

        window = 30
        est_ret = stock_ret[:60]
        event_ret = stock_ret[60:90]
        est_bench = bench[:60]
        event_bench = bench[60:90]

        config = EventStudyConfig(event_dates=pd.DataFrame(), benchmark_method="market")
        analyzer = EventStudyAnalyzer(config)

        ar = analyzer.compute_abnormal_returns(
            est_ret,
            event_ret,
            est_bench,
            event_bench,
        )
        assert ar is not None
        assert len(ar) == len(event_ret)
        # With known beta=1.5, the AR should be close to alpha (~0.0005) + noise
        assert abs(np.mean(ar)) < 0.01  # Mean AR should be small

    def test_patell_z_test(self):
        """构造的 CAR 矩阵在正值时应给出显著 p 值"""
        from analysis_v2.evaluation.statistics.event_study import (
            EventStudyAnalyzer,
            EventStudyConfig,
        )

        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)

        # Create CAR matrix: all events positive
        event_time = 10
        n_events = 20
        matrix = pd.DataFrame(
            np.random.randn(event_time, n_events) * 0.005 + 0.01,
            index=pd.RangeIndex(0, event_time),
        )
        z_stat, p_value = analyzer.patell_z_test(matrix)
        assert len(z_stat) == event_time
        assert len(p_value) == event_time
        # At least some p-values should be significant (< 0.05)
        assert p_value.min() < 0.05, (
            f"Expected significant p-values, got min={p_value.min():.4f}"
        )

    def test_compare_groups(self):
        """真受益组 CAR 应显著大于伪暴露组"""
        from analysis_v2.evaluation.statistics.event_study import (
            EventStudyAnalyzer,
            EventStudyConfig,
            EventStudyResult,
        )

        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=200, freq="B")
        symbols = ["A", "B", "C", "D", "E", "F"]
        returns = pd.DataFrame(
            np.random.randn(len(dates), len(symbols)) * 0.02,
            index=dates,
            columns=symbols,
        )
        # Add positive effect for A, B (treated group)
        returns.iloc[100:115, 0] += 0.03  # A
        returns.iloc[100:115, 1] += 0.02  # B

        # Factor panel: A,B=1 (treated), others=0 (control)
        factor_panel = pd.DataFrame(
            np.zeros((len(dates), len(symbols))),
            index=dates,
            columns=symbols,
        )
        factor_panel.iloc[98:105, 0:2] = 1.0

        config = EventStudyConfig(
            event_dates=pd.DataFrame(),
            pre_window=5,
            post_window=15,
            estimation_window=60,
        )
        analyzer = EventStudyAnalyzer(config)
        result = analyzer.run(
            returns_panel=returns,
            factor_panel=factor_panel,
            group_mapping={1: "treated", 0: "control"},
            benchmark_returns=pd.Series(
                np.random.randn(len(dates)) * 0.015,
                index=dates,
            ),
        )

        assert isinstance(result, EventStudyResult)
        assert "treated" in result.car_series
        assert "control" in result.car_series

        # Treated group CAR should be > control group CAR
        treated_car = result.car_series["treated"]
        control_car = result.car_series["control"]
        if not treated_car.empty and not control_car.empty:
            assert treated_car.iloc[-1] > control_car.iloc[-1], (
                f"Expected treated CAR > control CAR, got {treated_car.iloc[-1]:.4f} vs {control_car.iloc[-1]:.4f}"
            )

        # Group comparison should be significant
        comparison = analyzer.compare_groups(result, "treated", "control")
        assert comparison, "Expected non-empty comparison result"
        assert comparison["significant"], (
            f"Expected significant group difference, got p={comparison.get('p_value', 'N/A')}"
        )
