"""Tests for platform.evaluators — ML backtest metrics and stability diagnostics.

Alpha-lab-only evaluator modules (bootstrap, capacity, freshness, redundancy,
attribution, v2_metrics) were retired along with the mining/alpha-lab
pipeline (2026-07-17 — see docs/design/foundation_consolidation_plan_20260717.md).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.robustness.metrics_daily import (
    compute_all_metrics,
    compute_annualized_return,
    compute_annualized_vol,
    compute_calmar,
    compute_ic_series,
    compute_max_consecutive_loss,
    compute_max_drawdown,
    compute_sharpe,
    compute_sortino,
    compute_win_rate,
)


# =========================================================================
# metrics_daily — daily return-based metrics
# =========================================================================


class TestComputeAnnualizedReturn:
    def test_positive_returns(self) -> None:
        ret = pd.Series([0.001] * 252)
        r = compute_annualized_return(ret)
        assert r > 0.0

    def test_empty(self) -> None:
        assert compute_annualized_return(pd.Series([], dtype=float)) == 0.0

    def test_zero(self) -> None:
        ret = pd.Series([0.0] * 100)
        assert compute_annualized_return(ret) == 0.0


class TestComputeSharpe:
    def test_positive(self) -> None:
        ret = pd.Series([0.001] * 252)
        assert compute_sharpe(ret) > 0.0

    def test_zero_vol(self) -> None:
        assert compute_sharpe(pd.Series([0.0] * 10)) == 0.0

    def test_negative(self) -> None:
        ret = pd.Series([-0.001] * 252)
        assert compute_sharpe(ret) < 0.0


class TestComputeMaxDrawdown:
    def test_no_drawdown(self) -> None:
        ret = pd.Series([0.001] * 100)
        mdd = compute_max_drawdown(ret)
        assert mdd >= -1e-10  # near zero

    def test_known_drawdown(self) -> None:
        ret = pd.Series(
            [0.01, -0.02, 0.005]
        )  # cum: 1.01, 0.9898, 0.994749... — drawdown from 1.01
        mdd = compute_max_drawdown(ret)
        assert mdd < 0.0

    def test_empty(self) -> None:
        assert compute_max_drawdown(pd.Series([], dtype=float)) == 0.0


class TestComputeSortino:
    def test_positive(self) -> None:
        ret = pd.Series([0.001] * 252)
        assert compute_sortino(ret) >= 0.0

    def test_no_downside_returns_zero(self) -> None:
        ret = pd.Series([0.001] * 100)
        assert compute_sortino(ret) >= 0.0


class TestComputeCalmar:
    def test_positive(self) -> None:
        ret = pd.Series([0.001] * 252)
        assert compute_calmar(ret) >= 0.0

    def test_zero_dd(self) -> None:
        ret = pd.Series([0.0] * 100)
        assert compute_calmar(ret) == 0.0


class TestComputeWinRate:
    def test_all_positive(self) -> None:
        ret = pd.Series([0.001] * 100)
        assert compute_win_rate(ret) == 1.0

    def test_mixed(self) -> None:
        ret = pd.Series([0.001, -0.002, 0.003, -0.001, 0.002])
        assert 0.4 <= compute_win_rate(ret) <= 0.6

    def test_empty(self) -> None:
        assert compute_win_rate(pd.Series([], dtype=float)) == 0.0


class TestComputeMaxConsecutiveLoss:
    def test_no_losses(self) -> None:
        ret = pd.Series([0.001] * 10)
        assert compute_max_consecutive_loss(ret) == 0

    def test_consecutive_losses(self) -> None:
        ret = pd.Series([-0.001, -0.002, -0.003, 0.001, -0.001])
        assert compute_max_consecutive_loss(ret) == 3

    def test_empty(self) -> None:
        assert compute_max_consecutive_loss(pd.Series([], dtype=float)) == 0


class TestComputeAllMetrics:
    def test_basic(self) -> None:
        ret = pd.Series([0.001] * 252)
        m = compute_all_metrics(ret)
        assert "sharpe" in m
        assert "ann_return" in m
        assert "max_drawdown" in m
        assert m["n_days"] == 252

    def test_with_benchmark(self) -> None:
        ret = pd.Series([0.001] * 100)
        bench = pd.Series([0.0005] * 100)
        m = compute_all_metrics(ret, benchmark_returns=bench)
        assert "information_ratio" in m
        assert "beta" in m
        assert "alpha" in m

    def test_empty(self) -> None:
        m = compute_all_metrics(pd.Series([], dtype=float))
        assert "error" in m


# =========================================================================
# stability — rolling stability analysis
# =========================================================================


class TestStabilityAnalysis:
    @pytest.fixture
    def factor_panel(self) -> pd.DataFrame:
        dates = pd.bdate_range("2024-01-01", periods=60)
        symbols = ["A", "B"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        rng = np.random.RandomState(42)
        return pd.DataFrame(
            {
                "factor_col_1": rng.randn(len(idx)),
                "close": 100 + np.cumsum(rng.randn(len(idx)) * 0.01),
            },
            index=idx,
        )

    @pytest.fixture
    def close_panel(self, factor_panel: pd.DataFrame) -> pd.DataFrame:
        return factor_panel[["close"]]

    def test_rolling_metrics(
        self, factor_panel: pd.DataFrame, close_panel: pd.DataFrame
    ) -> None:
        from analysis_v2.evaluation.robustness.stability import rolling_metrics

        dates = pd.bdate_range("2024-01-01", periods=252)
        ret = pd.Series(np.random.randn(252) * 0.01, index=dates)
        result = rolling_metrics(ret)
        assert isinstance(result, pd.DataFrame), (
            f"Expected DataFrame, got {type(result)}"
        )
        assert "ann_return" in result.columns, f"Columns: {list(result.columns)}"
        assert len(result) > 0, "Expected non-empty result"

    def test_compute_stability_score(self) -> None:
        from analysis_v2.evaluation.robustness.stability import compute_stability_score

        rolling_df = pd.DataFrame(
            {
                "ann_return": [0.05, 0.04, 0.06, 0.03, 0.05],
                "sharpe": [1.2, 1.0, 1.5, 0.8, 1.3],
                "max_drawdown": [-0.02, -0.03, -0.01, -0.04, -0.02],
            }
        )
        score = compute_stability_score(rolling_df)
        assert isinstance(score, dict)
        assert "stability_score" in score
        assert "consistency" in score

    def test_year_by_year_analysis(self) -> None:
        from analysis_v2.evaluation.robustness.stability import year_by_year_analysis

        dates = pd.date_range("2024-01-01", periods=252, freq="D")
        returns = pd.Series(np.random.randn(252) * 0.01, index=dates)
        result = year_by_year_analysis(returns)
        assert isinstance(result, pd.DataFrame)
        assert 2024 in result["year"].values
