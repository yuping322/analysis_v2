"""Regression tests for the position_turnover helper.

Locks down the invariant that was broken in industry_risk_overlay_test.py:
the symmetric_difference must be computed between the PRE-rebalance position
and the new selection. Computing it after `prev_pos = new_pos` always
returns 0 (this bug previously caused avg_turnover to report 0.0 across
all 5 risk-overlay variants).
"""

from __future__ import annotations

import pytest

from scripts.research._shared_backtest import position_turnover


class TestPositionTurnover:
    def test_first_rebal_no_prev_pos_returns_zero(self):
        """First rebalance: prev_pos is None -> 0 turnover (nothing to compare)."""
        assert position_turnover(None, {"A", "B"}) == 0.0
        assert position_turnover(set(), {"A", "B"}) == 0.0

    def test_full_exit_returns_zero(self):
        """Full exit (new_pos empty) -> 0 (we report 0 to avoid div-by-zero
        noise; the cost-stress script treats this case separately)."""
        assert position_turnover({"A", "B"}, set()) == 0.0

    def test_no_change_returns_zero(self):
        assert position_turnover({"A", "B"}, {"A", "B"}) == 0.0

    def test_full_swap_returns_one(self):
        """All positions change: symmetric_difference = prev ∪ new, |.|=2n,
        n_changed = n, denominator = n -> ratio = 1.0."""
        assert position_turnover({"A", "B"}, {"C", "D"}) == 1.0

    def test_partial_change_is_one_over_total(self):
        # prev={A,B} -> new={A,C}: symmetric_difference={B,C}, |.|=2, n_changed=1
        # denominator = max(|new_pos|, 1) = 2 -> ratio = 0.5
        assert position_turnover({"A", "B"}, {"A", "C"}) == 0.5

    def test_regression_overlay_test_invariance(self):
        """Locks the regression that motivated the helper:
        Given consecutive rebalances, helper result must equal the naive
        inline computation that previously produced 0 by mistake."""
        # Simulate a real backtest turnover accumulation across 3 rebalances:
        # rebal 1: prev=None, new={A,B,C,D}  -> 0
        # rebal 2: prev={A,B,C,D}, new={A,C,E,F} -> sym_diff={B,D,E,F}=4, n_changed=2
        #          ratio = 2 / 4 = 0.5
        # rebal 3: prev={A,C,E,F}, new={A,B,E,F} -> sym_diff={B,C}=2, n_changed=1
        #          ratio = 1 / 4 = 0.25
        seq = [
            (None, {"A", "B", "C", "D"}),
            ({"A", "B", "C", "D"}, {"A", "C", "E", "F"}),
            ({"A", "C", "E", "F"}, {"A", "B", "E", "F"}),
        ]
        expected = [0.0, 0.5, 0.25]
        for (prev, new), want in zip(seq, expected, strict=True):
            assert position_turnover(prev, new) == pytest.approx(want)

        # And the SUM (the value `turnover_sum` actually aggregates):
        assert sum(position_turnover(p, n) for p, n in seq) == pytest.approx(0.75)
