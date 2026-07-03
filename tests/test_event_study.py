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
def event_study_analyzer():
    from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
    config = EventStudyConfig(event_dates=pd.DataFrame())
    return EventStudyAnalyzer(config)


class TestEventStudy:
    def test_event_study_basic(self, synthetic_returns, event_study_analyzer):
        from analysis_v2.evaluation.event_study import EventStudyConfig, EventStudyResult

        config = EventStudyConfig(
            event_dates=["2024-06-01"],
            pre_window=10,
            post_window=30,
            estimation_window=60,
        )
        result = event_study_analyzer.run(
            returns_panel=synthetic_returns,
            group_mapping={"A": "treated", "B": "control", "C": "control", "D": "control"},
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
        assert isinstance(car, float)
        assert abs(car - ar.sum()) < 1e-10

    def test_bhar_computation(self, event_study_analyzer):
        returns = pd.Series(np.random.randn(30) * 0.01 + 0.0005)
        benchmark = pd.Series(np.random.randn(30) * 0.01)
        bhar = event_study_analyzer.compute_bhar(returns, benchmark)
        assert isinstance(bhar, float)

    def test_insufficient_data(self, event_study_analyzer):
        returns = pd.Series(np.random.randn(3) * 0.01)
        benchmark = pd.Series(np.random.randn(3) * 0.01)
        result = event_study_analyzer.compute_abnormal_returns(
            "A", "2024-06-01", returns, benchmark
        )
        assert result is None or (
            isinstance(result, dict) and np.isnan(result.get("car", np.nan))
        )


class TestConditionalIC:
    def test_conditional_ic_import(self):
        from analysis_v2.evaluation.conditional_ic import compute_conditional_ic

        assert callable(compute_conditional_ic)

    def test_conditional_ic_basic(self):
        from analysis_v2.evaluation.conditional_ic import compute_conditional_ic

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
