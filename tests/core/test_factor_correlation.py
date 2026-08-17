"""Behavioral tests for core/factor_correlation.py.

Covers compute_factor_correlation, partial_ic, compute_factor_orthogonality,
and effective_number_of_bets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.factor_correlation import (
    FactorCorrelationResult,
    compute_factor_correlation,
    compute_factor_orthogonality,
    effective_number_of_bets,
    partial_ic,
)


# ── helpers ──────────────────────────────────────────────


def _make_panels(
    n_factors: int = 5,
    n_dates: int = 60,
    n_symbols: int = 50,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Create synthetic factor panels."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    symbols = [f"s{i:04d}" for i in range(n_symbols)]
    panels = {}
    for fi in range(n_factors):
        panels[f"factor_{fi}"] = pd.DataFrame(
            rng.normal(0, 1, (n_dates, n_symbols)),
            index=dates,
            columns=symbols,
        )
    return panels


def _make_returns(
    n_dates: int = 60,
    n_symbols: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Create synthetic returns panel."""
    rng = np.random.default_rng(seed + 1)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    symbols = [f"s{i:04d}" for i in range(n_symbols)]
    return pd.DataFrame(
        rng.normal(0.001, 0.02, (n_dates, n_symbols)),
        index=dates,
        columns=symbols,
    )


# ── compute_factor_correlation tests ─────────────────────


class TestComputeFactorCorrelation:
    """Core functionality and edge cases."""

    def test_returns_FactorCorrelationResult_with_correct_type(self):
        panels = _make_panels()
        result = compute_factor_correlation(panels)
        assert isinstance(result, FactorCorrelationResult)

    def test_correlation_matrix_shape(self):
        panels = _make_panels(n_factors=4)
        result = compute_factor_correlation(panels)
        assert result.correlation_matrix.shape == (4, 4)

    def test_diagonal_is_one(self):
        panels = _make_panels(n_factors=3)
        result = compute_factor_correlation(panels)
        np.testing.assert_array_almost_equal(
            np.diag(result.correlation_matrix.values), [1.0, 1.0, 1.0]
        )

    def test_symmetric(self):
        panels = _make_panels(n_factors=5)
        result = compute_factor_correlation(panels)
        mat = result.correlation_matrix.values
        np.testing.assert_array_almost_equal(mat, mat.T)

    def test_near_collinear_pairs_detected(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=60, freq="B")
        symbols = [f"s{i:04d}" for i in range(50)]
        base = rng.normal(0, 1, (60, 50))
        panels = {
            "a": pd.DataFrame(base, index=dates, columns=symbols),
            "b": pd.DataFrame(
                base + rng.normal(0, 0.1, (60, 50)), index=dates, columns=symbols
            ),
            "c": pd.DataFrame(rng.normal(0, 1, (60, 50)), index=dates, columns=symbols),
        }
        result = compute_factor_correlation(panels, collinearity_threshold=0.5)
        assert len(result.near_collinear_pairs) >= 1

    def test_single_factor(self):
        panels = _make_panels(n_factors=1)
        result = compute_factor_correlation(panels)
        assert result.condition_number == 1.0
        assert result.effective_number_of_bets == 1.0

    def test_empty_panels(self):
        result = compute_factor_correlation({})
        assert result.condition_number == 1.0
        assert result.effective_number_of_bets == 0.0

    def test_zero_intersection(self):
        panels = _make_panels(n_factors=2, n_dates=30, n_symbols=20)
        # Override one panel with completely disjoint dates
        dates2 = pd.date_range("2025-01-01", periods=30, freq="B")
        symbols2 = [f"t{i:04d}" for i in range(20)]
        panels["disjoint"] = pd.DataFrame(
            np.random.default_rng(42).normal(0, 1, (30, 20)),
            index=dates2,
            columns=symbols2,
        )
        result = compute_factor_correlation(panels)
        assert result.condition_number == float("inf")
        assert result.effective_number_of_bets == 0.0

    def test_less_than_10_stocks_per_date_returns_empty(self):
        panels = _make_panels(n_dates=20, n_symbols=5)
        result = compute_factor_correlation(panels)
        assert result.condition_number == float("inf")

    def test_pearson_method_works(self):
        panels = _make_panels()
        result_s = compute_factor_correlation(panels, method="spearman")
        result_p = compute_factor_correlation(panels, method="pearson")
        assert isinstance(result_s, FactorCorrelationResult)
        assert isinstance(result_p, FactorCorrelationResult)

    def test_eigenvalues_non_negative(self):
        panels = _make_panels(n_factors=5)
        result = compute_factor_correlation(panels)
        if len(result.eigenvalues) > 0:
            assert (result.eigenvalues >= -1e-10).all()

    def test_effective_number_of_bets_reasonable_range(self):
        panels = _make_panels(n_factors=5)
        result = compute_factor_correlation(panels)
        assert 1.0 <= result.effective_number_of_bets <= 5.0


# ── partial_ic tests ─────────────────────────────────────


class TestPartialIC:
    """Partial IC computation."""

    def test_returns_series(self):
        panels = _make_panels(n_factors=3)
        rets = _make_returns()
        control = {"c1": panels["factor_0"], "c2": panels["factor_1"]}
        result = partial_ic(panels["factor_2"], rets, control)
        assert isinstance(result, pd.Series)

    def test_empty_control_returns_series(self):
        panels = _make_panels(n_factors=1)
        rets = _make_returns()
        result = partial_ic(panels["factor_0"], rets, {})
        assert isinstance(result, pd.Series)

    def test_no_common_symbols_returns_empty(self):
        panels = _make_panels(n_dates=20, n_symbols=10)
        rets = _make_returns(n_dates=20, n_symbols=10)
        rets.columns = [f"x{i:04d}" for i in range(10)]
        result = partial_ic(panels["factor_0"], rets, {})
        assert isinstance(result, pd.Series)
        assert len(result) == 0

    def test_with_rank_method(self):
        panels = _make_panels(n_factors=3)
        rets = _make_returns()
        control = {"c1": panels["factor_0"]}
        result = partial_ic(panels["factor_1"], rets, control, method="rank")
        assert isinstance(result, pd.Series)

    def test_with_pearson_method(self):
        panels = _make_panels(n_factors=3)
        rets = _make_returns()
        control = {"c1": panels["factor_0"]}
        result = partial_ic(panels["factor_1"], rets, control, method="pearson")
        assert isinstance(result, pd.Series)

    def test_min_stocks_threshold(self):
        panels = _make_panels(n_factors=3, n_dates=20, n_symbols=50)
        rets = _make_returns(n_dates=20, n_symbols=50)
        control = {"c1": panels["factor_0"]}
        result = partial_ic(panels["factor_1"], rets, control, min_stocks=100)
        assert len(result) == 0


# ── compute_factor_orthogonality tests ───────────────────


class TestComputeFactorOrthogonality:
    """Gram-Schmidt orthogonalization."""

    def test_returns_two_dataframes(self):
        panels = _make_panels(n_factors=3)
        orig, orth = compute_factor_orthogonality(panels)
        assert isinstance(orig, pd.DataFrame)
        assert isinstance(orth, pd.DataFrame)

    def test_orthogonal_matrix_less_correlated(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=60, freq="B")
        symbols = [f"s{i:04d}" for i in range(50)]
        base = rng.normal(0, 1, (60, 50))
        panels = {
            "a": pd.DataFrame(base, index=dates, columns=symbols),
            "b": pd.DataFrame(
                base + rng.normal(0, 0.3, (60, 50)), index=dates, columns=symbols
            ),
        }
        orig, orth = compute_factor_orthogonality(panels)
        orig_off_diag = abs(orig.values[0, 1])
        orth_off_diag = abs(orth.values[0, 1])
        assert orig_off_diag >= orth_off_diag

    def test_single_factor(self):
        panels = _make_panels(n_factors=1)
        orig, orth = compute_factor_orthogonality(panels)
        assert orig.shape == (1, 1)
        assert orth.shape == (1, 1)

    def test_empty_panels(self):
        orig, orth = compute_factor_orthogonality({})
        assert orig.empty
        assert orth.empty

    def test_disjoint_dates_returns_empty(self):
        panels = _make_panels(n_factors=2, n_dates=30, n_symbols=20)
        dates2 = pd.date_range("2025-01-01", periods=30, freq="B")
        symbols2 = [f"t{i:04d}" for i in range(20)]
        panels["disjoint"] = pd.DataFrame(
            np.random.default_rng(42).normal(0, 1, (30, 20)),
            index=dates2,
            columns=symbols2,
        )
        orig, _orth = compute_factor_orthogonality(panels)
        assert orig.isna().all().all() or orig.values.sum() == 0


# ── effective_number_of_bets tests ───────────────────────


class TestEffectiveNumberOfBets:
    """Effective Number of Bets computation."""

    def test_identity_matrix(self):
        corr = pd.DataFrame([[1.0, 0.0], [0.0, 1.0]])
        enb = effective_number_of_bets(corr)
        assert enb == pytest.approx(2.0, rel=0.1)

    def test_highly_correlated(self):
        corr = pd.DataFrame([[1.0, 0.99], [0.99, 1.0]])
        enb = effective_number_of_bets(corr)
        assert enb < 1.5

    def test_singleton(self):
        corr = pd.DataFrame([[1.0]])
        enb = effective_number_of_bets(corr)
        assert enb == pytest.approx(1.0, abs=0.01)

    def test_all_zero_sum_returns_one(self):
        corr = pd.DataFrame([[0.0, 0.0], [0.0, 0.0]])
        enb = effective_number_of_bets(corr)
        assert enb >= 1.0

    def test_four_independent_factors(self):
        corr = pd.DataFrame(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        enb = effective_number_of_bets(corr)
        assert enb == pytest.approx(4.0, rel=0.1)
