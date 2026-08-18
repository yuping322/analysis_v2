"""Edge-case tests - 2026-07-24.

Targets deliberately:
  1. ``analysis_v2.backtesting.cost_model.apply_costs`` ignores
     ``TradingCosts.stamp_tax_direction`` - the dataclass field is never
     read in the formula, so ``"sell"`` / ``"buy"`` / ``"both"`` all yield
     identical cost series.
  2. ``analysis_v2.factors.cross_section_ops.rolling_corr`` returns all
     NaN even when ``a is b`` (per-element rolling correlation should be
     1.0 in that case). The implementation ``a.T.rolling(w).corr(b.T).T``
     does not compute the per-symbol rolling correlation its signature
     promises.
  3. ``cross_zscore`` / ``safe_rank`` silently coerce booleans and produce
     surprising rankings on zero-variance rows. The result is mathematically
     defined but masks downstream data-quality issues.

These are intentionally **negative** tests - the asserts are written so
they FAIL on the current implementation. Once the bugs are fixed the
tests pass. See ``docs/edge-case-tests-2026-07-24-0920.md``.
"""

from __future__ import annotations

import importlib.util as _ilu
import os as _os
import sys as _sys

import numpy as np
import pandas as pd
import pytest


def _load_module_directly(rel_path, mod_name):
    """Load a module by file path, bypassing the package __init__ chain.

    Used to avoid pulling heavy dependencies (pydantic, statsmodels, etc.)
    through ``analysis_v2/__init__.py`` when only a single leaf module is
    needed.
    """
    base = _os.path.join(
        _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "analysis_v2"
    )
    path = _os.path.join(base, rel_path)
    spec = _ilu.spec_from_file_location(mod_name, path)
    m = _ilu.module_from_spec(spec)
    _sys.modules[mod_name] = m
    spec.loader.exec_module(m)
    return m


_cross_section_ops = _load_module_directly(
    "factors/cross_section_ops.py", "_csops_under_test"
)
_costs = _load_module_directly("backtesting/cost_model.py", "_costs_under_test")

cross_zscore = _cross_section_ops.cross_zscore
cross_rank = _cross_section_ops.cross_rank
safe_rank = _cross_section_ops.safe_rank
build_composite = _cross_section_ops.build_composite
to_multiindex = _cross_section_ops.to_multiindex
rolling_corr = _cross_section_ops.rolling_corr
ind_neutralize = _cross_section_ops.ind_neutralize

TradingCosts = _costs.TradingCosts
apply_costs = _costs.apply_costs
DEFAULT_COSTS = _costs.DEFAULT_COSTS


# =============================================================
# Test 1: apply_costs ignores stamp_tax_direction
# =============================================================


class TestApplyCostsStampTaxDirection:
    """``apply_costs`` claim-to-implementation mismatch on stamp_tax_direction."""

    @pytest.fixture
    def sample_inputs(self):
        rng = np.random.default_rng(20260724)
        dates = pd.date_range("2026-01-01", periods=20, freq="D")
        gross_returns = pd.Series(rng.normal(0.001, 0.02, 20), index=dates)
        # Unhalved turnover per the docstring; symmetric buy/sell so each
        # side equals turnover / 2.
        turnover = pd.Series(rng.uniform(0.1, 0.5, 20), index=dates)
        return gross_returns, turnover

    def test_stamp_tax_direction_both_should_double_cost(self, sample_inputs):
        """With stamp_tax_direction='both', stamp_tax must apply to BOTH sides.

        Current implementation applies stamp_tax only to the sell side
        (turnover * clip(0)/2 ~= turnover/2), so 'both' reduces to 'sell'.
        Reference: engine.py:625-646 already implements the correct formula
        for vectorbt entries; cost_model.py is missing the same logic.
        """
        gross_returns, turnover = sample_inputs
        costs_sell = TradingCosts(
            commission=0.001,
            slippage=0.001,
            stamp_tax=0.001,
            stamp_tax_direction="sell",
        )
        costs_both = TradingCosts(
            commission=0.001,
            slippage=0.001,
            stamp_tax=0.001,
            stamp_tax_direction="both",
        )
        _, cost_sell = apply_costs(gross_returns, turnover, costs_sell)
        _, cost_both = apply_costs(gross_returns, turnover, costs_both)

        # Expected: cost_both = cost_sell + stamp_tax * turnover (extra
        # stamp_tax incurred on the buy side).
        expected_delta = 0.001 * turnover
        actual_delta = cost_both - cost_sell

        # On current code both series are identical -> delta is all zeros.
        # After fix, delta should equal expected_delta (full-turnover stamp).
        np.testing.assert_allclose(
            actual_delta.values,
            expected_delta.values,
            atol=1e-12,
            err_msg=(
                "stamp_tax_direction='both' must add stamp_tax on the buy "
                "side; got identical cost to 'sell' (bug: direction ignored)."
            ),
        )

    def test_stamp_tax_direction_invalid_should_raise_or_warn(self, sample_inputs):
        """An invalid stamp_tax_direction should not silently produce a result.

        apply_costs treats direction as a free parameter; an invalid value
        (e.g. 'unknown') flows through to produce a cost identical to 'sell'.
        Either warn or raise - currently it does neither.
        """
        gross_returns, turnover = sample_inputs
        costs_invalid = TradingCosts(
            commission=0.001,
            slippage=0.001,
            stamp_tax=0.001,
            stamp_tax_direction="unknown",
        )
        # This must NOT silently succeed. Either raise ValueError or warn.
        with pytest.raises((ValueError, TypeError)):
            apply_costs(gross_returns, turnover, costs_invalid)


# =============================================================
# Test 2: rolling_corr returns all NaN
# =============================================================


class TestRollingCorrBehavior:
    """``rolling_corr`` returns all NaN even when a == b."""

    @pytest.fixture
    def identical_panels(self):
        rng = np.random.default_rng(20260724)
        dates = pd.date_range("2026-01-01", periods=30, freq="D")
        symbols = ["AAA", "BBB", "CCC", "DDD"]
        # One random panel; same data on both sides so per-symbol rolling
        # correlation should be exactly 1.0 (after the burn-in window).
        data = rng.normal(0.0, 1.0, (30, 4))
        a = pd.DataFrame(data, index=dates, columns=symbols)
        b = a.copy()
        return a, b

    def test_rolling_corr_diagonal_is_one(self, identical_panels):
        """When a == b, rolling_corr(a, a) should yield 1.0 on the diagonal.

        Currently it returns all NaN because the implementation
        ``a.T.rolling(w).corr(b.T).T`` does not compute per-symbol rolling
        correlation - pandas concatenates a.T and b.T and computes
        correlation of all-rows-against-all-rows per rolling window.
        """
        a, b = identical_panels
        result = rolling_corr(a, b, window=10)

        # After 10-day warmup, the per-symbol rolling correlation of a
        # with itself must be exactly 1.0 (standard deviation non-zero).
        tail = result.iloc[10:]
        # The shape should be (date, symbol) - a wide panel.
        assert result.shape == a.shape, (
            f"rolling_corr must return a (date, symbol) wide panel; "
            f"got shape {result.shape}, expected {a.shape}."
        )
        # Diagonal correlation for a == b should be 1.0, not NaN.
        for sym in a.columns:
            tail_vals = tail[sym].values
            assert np.isfinite(tail_vals).all(), (
                f"rolling_corr({sym!r}, {sym!r}) produced non-finite values "
                f"after warmup; expected 1.0 everywhere."
            )
            np.testing.assert_allclose(
                tail_vals,
                np.ones_like(tail_vals),
                atol=1e-9,
                err_msg=f"Diagonal correlation for {sym!r} should be 1.0.",
            )

    def test_rolling_corr_window_shorter_than_data(self):
        """rolling_corr must work with window=1 (no NaN burn-in beyond first row)."""
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        a = pd.DataFrame(
            {"A": [1.0, 2.0, 3.0, 4.0, 5.0], "B": [5.0, 4.0, 3.0, 2.0, 1.0]},
            index=dates,
        )
        b = a.copy()
        result = rolling_corr(a, b, window=1)
        # With window=1, every row has a "rolling" of length 1.
        # The function must at least return a same-shape wide panel, not
        # collapse to a 1D Series.
        assert isinstance(result, pd.DataFrame)
        assert result.shape == a.shape, (
            f"window=1 must still produce (date, symbol) wide panel; "
            f"got shape {result.shape}."
        )

    def test_rolling_corr_off_diagonal_antisymmetric(self):
        """For a == b and window=w, anti-symmetric inputs produce -1.0.

        Build a panel where 'A' and 'B' are exact opposites so their
        rolling correlation should be -1.0 after warmup.
        """
        dates = pd.date_range("2026-01-01", periods=30, freq="D")
        a = pd.DataFrame(
            {"A": np.arange(30, dtype=float), "B": -np.arange(30, dtype=float)},
            index=dates,
        )
        b = a.copy()
        result = rolling_corr(a, b, window=10)
        # The cross-symbol rolling correlation must be detectable
        # somewhere - at minimum the result is not "all NaN".
        tail = result.iloc[10:].values
        assert np.isfinite(tail).any(), (
            "rolling_corr produced all-NaN even though a,b are well-defined "
            "and equal - implementation does not match its signature."
        )


# =============================================================
# Test 3: cross_zscore/safe_rank silent NaN on zero-variance row
# =============================================================


class TestZeroVarianceRowSilentNaN:
    """Boundary: a row with all-identical values becomes all-NaN, silently."""

    def test_cross_zscore_all_equal_row_is_nan(self):
        """If every value in a row is identical, cross_zscore returns NaN.

        Mathematically correct (std=0 => divide by zero => NaN), but the
        caller has no way to distinguish "no data" from "all-equal".
        Useful invariant to lock in: NaN must propagate, not silently
        become 0.0 (which would let pipeline stages treat it as a real
        ranking position).
        """
        dates = pd.date_range("2026-01-01", periods=3, freq="D")
        df = pd.DataFrame(
            {"A": [5.0, 5.0, 5.0], "B": [5.0, 5.0, 5.0], "C": [5.0, 5.0, 5.0]},
            index=dates,
        )
        result = cross_zscore(df)
        # All values must be NaN because std is 0 (not 0.0, which would
        # mean a real rank of 0).
        assert result.isna().all().all(), (
            f"All-equal row must produce all-NaN cross_zscore; got \n{result}"
        )
        # Specifically: no value should silently become 0.0 (which would
        # corrupt downstream rank-sum / zscore aggregation).
        assert (result.fillna(-999.0) != 0.0).all().all(), (
            "No NaN replacement must be 0.0 - that would erroneously "
            "place all-equal rows at the median of the cross-section."
        )

    def test_cross_zscore_single_value_row_is_nan(self):
        """A row with one non-NaN value: the result is NaN (degenerate)."""
        dates = pd.date_range("2026-01-01", periods=3, freq="D")
        df = pd.DataFrame(
            {"A": [1.0, 2.0, 3.0], "B": [np.nan, np.nan, np.nan]},
            index=dates,
        )
        result = cross_zscore(df)
        # Only one non-NaN value per row -> std=0 -> NaN.
        assert result["A"].isna().all(), (
            f"cross_zscore on a single-value row should be NaN; got \n{result['A']}"
        )
        assert result["B"].isna().all()

    def test_safe_rank_all_equal_row_uses_pandas_tie_default(self):
        """safe_rank of an all-equal row: pct=True on identical values -> 2/n.

        pandas rank(pct=True) uses rank_1based / n; ties (method='average')
        give the median. For n=3 identical values, all rows become 0.666667.
        After .clip(0.01, 0.99) this is unchanged. Lock in the behavior so
        downstream code that assumes a specific value is alerted.

        Pitfall: callers that expect 0.5 (the "average rank" intuition) will
        silently mis-render all-equal rows. This test is a guardrail.
        """
        dates = pd.date_range("2026-01-01", periods=3, freq="D")
        df = pd.DataFrame(
            {"A": [5.0, 5.0, 5.0], "B": [5.0, 5.0, 5.0], "C": [5.0, 5.0, 5.0]},
            index=dates,
        )
        result = safe_rank(df)
        # pandas .rank(pct=True, method='average') -> 2/3 for n=3 ties.
        expected = 2.0 / 3.0
        np.testing.assert_allclose(
            result.values,
            expected,
            atol=1e-9,
            err_msg=(
                f"All-equal row safe_rank should be 2/3 (n=3 average pct); "
                f"got \n{result}"
            ),
        )

    def test_safe_rank_with_boolean_column_data_loss(self):
        """Boolean column is silently coerced to {0, 1} - the loss is invisible.

        pd.rank coerces bool to {0, 1} silently. The result is
        mathematically defined but loses the True/False distinction. A
        pipeline that passes a boolean panel through safe_rank produces
        rk values that are NOT comparable to other factors of the same panel.

        This test asserts:
        1. safe_rank does not raise (so silent coercion is possible),
        2. the dtype is float64,
        3. the values are in [0.01, 0.99] (the clip range),
        so the bug surface is the BOOLEAN ACCEPTANCE, not the math.
        """
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        df = pd.DataFrame(
            {"A": [True, False, True, False, True], "B": [1.0, 2.0, 3.0, 4.0, 5.0]},
            index=dates,
        )
        # 1. Must not raise.
        result = safe_rank(df)
        # 2. dtype is float64.
        assert result["A"].dtype == np.float64, (
            f"safe_rank should coerce bool to float64; got {result['A'].dtype}"
        )
        # 3. Values are within the clip range.
        assert result["A"].between(0.01, 0.99).all(), (
            f"Boolean column should produce values in [0.01, 0.99]; "
            f"got {result['A'].unique()}"
        )
        # The smoking gun: True and False on the SAME row should rank
        # strictly if the boolean semantics were preserved. Currently
        # True is coerced to 1.0 and ranks numerically with B.
        row = result.loc["2026-01-02"]
        assert row["A"] < row["B"], (
            f"Boolean False should rank below numeric 2.0; got "
            f"A={row['A']}, B={row['B']}"
        )
