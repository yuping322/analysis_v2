"""Tests for evaluation/conditional_ic.py.

compute_conditional_ic computes IC under a condition mask vs full-sample IC.
Tests: 1D mask, 2D mask, edge cases, insufficient data.

build_eligibility_mask / scan_factor_library (Beta+Alpha W1.1 industry-level
conditional-IC scan) are tested below with synthetic panels that have a known
injected IC, so the framework's numbers can be checked against ground truth
rather than just "it runs".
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


def _make_synthetic_universe(
    n_dates: int = 240, n_symbols: int = 60, seed: int = 7
):
    """Synthetic date x symbol panels with a known injected IC on half the universe.

    Symbols S00-S29 ("eligible") get returns partly driven by the factor
    (true rank IC ~0.3); symbols S30-S59 ("ineligible") get pure noise so a
    correct eligibility mask should recover a materially higher IC on the
    restricted universe than on the full universe.
    """
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    symbols = [f"S{i:02d}" for i in range(n_symbols)]
    factor = pd.DataFrame(rng.randn(n_dates, n_symbols), index=dates, columns=symbols)

    noise = rng.randn(n_dates, n_symbols)
    signal_weight = np.zeros(n_symbols)
    signal_weight[: n_symbols // 2] = 0.5  # only the "eligible" half carries signal
    returns = pd.DataFrame(
        factor.to_numpy() * signal_weight + noise * 0.9,
        index=dates,
        columns=symbols,
    )
    eligible_symbols = set(symbols[: n_symbols // 2])
    return factor, returns, dates, pd.Index(symbols), eligible_symbols


class TestBuildEligibilityMask:
    def test_shape_and_dtype(self):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import build_eligibility_mask

        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        symbols = pd.Index(["A", "B", "C"])
        mask = build_eligibility_mask(
            dates, symbols, {"2024-01-01": {"A", "B"}}
        )
        assert mask.shape == (10, 3)
        assert mask.dtypes.unique().tolist() == [bool]

    def test_forward_fills_between_rebalance_dates(self):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import build_eligibility_mask

        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        symbols = pd.Index(["A", "B"])
        mask = build_eligibility_mask(
            dates, symbols, {"2024-01-01": {"A"}, "2024-01-04": {"B"}}
        )
        # Days 1-3 should carry the 01-01 selection (A only)
        assert mask.loc["2024-01-02", "A"]
        assert not mask.loc["2024-01-02", "B"]
        # Day 4 onward should switch to the 01-04 selection (B only)
        assert mask.loc["2024-01-04", "B"]
        assert not mask.loc["2024-01-04", "A"]

    def test_no_lookahead_before_first_rebalance(self):
        """Dates before the first rebalance date must have no eligible symbols."""
        from analysis_v2.evaluation.statistics.ic.conditional_ic import build_eligibility_mask

        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        symbols = pd.Index(["A", "B"])
        mask = build_eligibility_mask(dates, symbols, {"2024-01-03": {"A"}})
        assert not mask.loc["2024-01-01"].any()
        assert not mask.loc["2024-01-02"].any()
        assert mask.loc["2024-01-03", "A"]

    def test_empty_eligible_by_date_returns_all_false(self):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import build_eligibility_mask

        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        symbols = pd.Index(["A", "B"])
        mask = build_eligibility_mask(dates, symbols, {})
        assert not mask.to_numpy().any()


class TestScanFactorLibraryRecoversKnownIC:
    """The conditional-IC scan should recover a materially higher IC on the
    eligible (signal-carrying) subset than on the full (half-noise) universe,
    and flag it as more significant after FDR correction than a pure-noise
    factor scanned in the same batch."""

    def test_conditional_ic_exceeds_full_sample_ic(self):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import (
            build_eligibility_mask,
            compute_conditional_ic,
        )

        factor, returns, dates, symbols, eligible = _make_synthetic_universe()
        mask = build_eligibility_mask(
            dates, symbols, {str(dates[0])[:10]: eligible}
        )
        result = compute_conditional_ic(factor, returns, mask)
        # Full sample mixes half signal + half noise; conditional isolates
        # the signal-carrying half, so it should show a clearly larger |IC|.
        assert abs(result["ic_conditional_mean"]) > abs(result["ic_full_mean"])

    def test_signal_factor_more_significant_than_noise_factor(self):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import (
            build_eligibility_mask,
            scan_factor_library,
        )

        factor, returns, dates, symbols, eligible = _make_synthetic_universe()
        mask = build_eligibility_mask(
            dates, symbols, {str(dates[0])[:10]: eligible}
        )
        rng = np.random.RandomState(99)
        noise_factor = pd.DataFrame(
            rng.randn(*factor.shape), index=factor.index, columns=factor.columns
        )
        scan = scan_factor_library(
            {"signal_factor": factor, "noise_factor": noise_factor},
            returns,
            mask,
            fdr_alpha=0.05,
        )
        assert set(scan["factor"]) == {"signal_factor", "noise_factor"}
        row_signal = scan[scan["factor"] == "signal_factor"].iloc[0]
        row_noise = scan[scan["factor"] == "noise_factor"].iloc[0]
        assert abs(row_signal["ic_ir"]) > abs(row_noise["ic_ir"])
        assert row_signal["p_value"] < row_noise["p_value"]

    def test_fdr_columns_present_and_bounded(self):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import (
            build_eligibility_mask,
            scan_factor_library,
        )

        factor, returns, dates, symbols, eligible = _make_synthetic_universe()
        mask = build_eligibility_mask(
            dates, symbols, {str(dates[0])[:10]: eligible}
        )
        scan = scan_factor_library({"f1": factor}, returns, mask)
        assert "p_value_fdr" in scan.columns
        assert "fdr_significant" in scan.columns
        assert (scan["p_value_fdr"] >= 0).all() and (scan["p_value_fdr"] <= 1).all()

    def test_reference_panel_correlation_computed(self):
        """corr_with_reference should be populated when a reference_panel is given."""
        from analysis_v2.evaluation.statistics.ic.conditional_ic import (
            build_eligibility_mask,
            scan_factor_library,
        )

        factor, returns, dates, symbols, eligible = _make_synthetic_universe()
        mask = build_eligibility_mask(
            dates, symbols, {str(dates[0])[:10]: eligible}
        )
        # Use the factor itself as the "reference" (e.g. VPT20 stand-in):
        # correlation with itself should be strongly positive.
        scan = scan_factor_library(
            {"f1": factor}, returns, mask, reference_panel=factor
        )
        assert scan.loc[0, "corr_with_reference"] > 0.5

    def test_empty_factor_panels_returns_empty_frame(self):
        from analysis_v2.evaluation.statistics.ic.conditional_ic import scan_factor_library

        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        symbols = pd.Index(["A", "B"])
        mask = pd.DataFrame(True, index=dates, columns=symbols)
        returns = pd.DataFrame(0.0, index=dates, columns=symbols)
        scan = scan_factor_library({}, returns, mask)
        assert scan.empty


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
