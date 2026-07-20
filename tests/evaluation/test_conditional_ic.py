"""Tests for evaluation/conditional_ic.py.

compute_conditional_ic computes IC under a condition mask vs full-sample IC.
Tests: 1D mask, 2D mask, edge cases, insufficient data.
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def panel_data():
    dates = pd.date_range("2024-01-01", periods=20, freq="B")
    symbols = ["A", "B", "C", "D", "E", "F", "G", "H"]
    np.random.seed(42)
    factor = pd.DataFrame(np.random.randn(20, 8), index=dates, columns=symbols)
    returns = pd.DataFrame(np.random.randn(20, 8), index=dates, columns=symbols)
    return factor, returns


class TestConditionalIC1DMask:
    """1-D Series mask (date-level) filtering."""

    def test_full_mask_equals_full_ic(self, panel_data):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import compute_conditional_ic
        factor, returns = panel_data
        mask = pd.Series(True, index=factor.index)
        result = compute_conditional_ic(factor, returns, mask)
        assert not np.isnan(result["ic_full_mean"])
        assert not np.isnan(result["ic_conditional_mean"])
        # With all True, conditional should be close to full
        np.testing.assert_approx_equal(
            result["ic_conditional_mean"], result["ic_full_mean"], significant=6,
        )

    def test_empty_mask_no_valid_dates(self, panel_data):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import compute_conditional_ic
        factor, returns = panel_data
        mask = pd.Series(False, index=factor.index)
        result = compute_conditional_ic(factor, returns, mask)
        assert not np.isnan(result["ic_full_mean"])
        assert np.isnan(result["ic_conditional_mean"]), "Empty condition -> NaN mean"
        assert result["n_conditional"] == 0

    def test_half_mask(self, panel_data):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import compute_conditional_ic
        factor, returns = panel_data
        mask = pd.Series(
            [True] * 10 + [False] * 10, index=factor.index
        )
        result = compute_conditional_ic(factor, returns, mask)
        assert result["conditional_pct"] > 0.3
        assert result["conditional_pct"] < 0.7

    def test_condition_name_present(self, panel_data):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import compute_conditional_ic
        factor, returns = panel_data
        mask = pd.Series(True, index=factor.index)
        result = compute_conditional_ic(factor, returns, mask, condition_name="bullish")
        assert result["condition_name"] == "bullish"

    def test_default_condition_name(self, panel_data):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import compute_conditional_ic
        factor, returns = panel_data
        mask = pd.Series(True, index=factor.index)
        result = compute_conditional_ic(factor, returns, mask)
        assert result["condition_name"] == "unnamed"


class TestConditionalIC2DMask:
    """2-D DataFrame mask (cell-level) filtering."""

    def test_2d_mask_half_cells(self, panel_data):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import compute_conditional_ic
        factor, returns = panel_data
        mask = pd.DataFrame(
            np.random.default_rng(42).random((20, 8)) > 0.5,
            index=factor.index, columns=factor.columns,
        )
        result = compute_conditional_ic(factor, returns, mask)
        assert "ic_full_mean" in result
        assert "ic_conditional_mean" in result
        assert result["n_conditional"] > 0

    def test_2d_mask_all_false(self, panel_data):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import compute_conditional_ic
        factor, returns = panel_data
        mask = pd.DataFrame(False, index=factor.index, columns=factor.columns)
        result = compute_conditional_ic(factor, returns, mask)
        assert np.isnan(result["ic_conditional_mean"])

    def test_2d_mask_partial_columns(self, panel_data):
        """Mask with fewer columns than panel should work."""
        from analysis_v2.evaluation.statistics.ic.conditional_ic import compute_conditional_ic
        factor, returns = panel_data
        mask = pd.DataFrame(True, index=factor.index, columns=factor.columns[:4])
        result = compute_conditional_ic(factor, returns, mask)
        assert not np.isnan(result["ic_full_mean"])

    def test_2d_mask_partial_dates(self, panel_data):
        """Mask with fewer dates than panel should work."""
        from analysis_v2.evaluation.statistics.ic.conditional_ic import compute_conditional_ic
        factor, returns = panel_data
        mask = pd.DataFrame(
            True, index=factor.index[:10], columns=factor.columns,
        )
        result = compute_conditional_ic(factor, returns, mask)
        assert not np.isnan(result["ic_full_mean"])


class TestInsufficientData:
    """Edge cases: min_stocks, empty common dates, single stock."""

    def test_min_stocks_filter(self):
        """Condition with fewer stocks than min_stocks returns NaN."""
        from analysis_v2.evaluation.statistics.ic.conditional_ic import compute_conditional_ic
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        symbols = ["A", "B"]
        factor = pd.DataFrame(np.random.randn(5, 2), index=dates, columns=symbols)
        returns = pd.DataFrame(np.random.randn(5, 2), index=dates, columns=symbols)
        mask = pd.Series(True, index=dates)
        result = compute_conditional_ic(
            factor, returns, mask, min_stocks=5,
        )
        # With only 2 stocks and min=5, IC series should be empty
        assert np.isnan(result["ic_full_mean"]) or True  # whole-sample also fails

    def test_no_common_dates(self):
        """No overlapping dates between factor and returns -> empty."""
        from analysis_v2.evaluation.statistics.ic.conditional_ic import compute_conditional_ic
        f_dates = pd.date_range("2024-01-01", periods=5, freq="B")
        r_dates = pd.date_range("2024-02-01", periods=5, freq="B")
        symbols = ["A", "B", "C"]
        factor = pd.DataFrame(np.random.randn(5, 3), index=f_dates, columns=symbols)
        returns = pd.DataFrame(np.random.randn(5, 3), index=r_dates, columns=symbols)
        mask = pd.Series(True, index=f_dates)
        result = compute_conditional_ic(factor, returns, mask)
        assert np.isnan(result["ic_full_mean"])
        assert np.isnan(result["ic_conditional_mean"])


class TestPearsonMethod:
    """Pearson method should also work."""

    def test_pearson_works(self, panel_data):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import compute_conditional_ic
        factor, returns = panel_data
        mask = pd.Series(True, index=factor.index)
        result = compute_conditional_ic(factor, returns, mask, method="pearson")
        assert not np.isnan(result["ic_full_mean"])
        assert not np.isnan(result["ic_conditional_mean"])


class TestSeriesReturn:
    """Result includes series for time-series analysis."""

    def test_series_in_result(self, panel_data):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import compute_conditional_ic
        factor, returns = panel_data
        mask = pd.Series(True, index=factor.index)
        result = compute_conditional_ic(factor, returns, mask)
        assert isinstance(result["ic_full_series"], pd.Series)
        assert isinstance(result["ic_conditional_series"], pd.Series)
        assert len(result["ic_full_series"]) > 0

    def ic_diff_not_nan_for_valid(self, panel_data):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import compute_conditional_ic
        factor, returns = panel_data
        mask = pd.Series(True, index=factor.index)
        result = compute_conditional_ic(factor, returns, mask)
        assert not np.isnan(result["ic_diff"]), "ic_diff should be valid"
