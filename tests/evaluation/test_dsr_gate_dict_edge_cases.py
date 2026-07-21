"""Behavioral tests for DSRGate._extract_ic with dict returns edge cases.

Covers the new code path added in dsr_gate.py:
  if isinstance(returns, dict):
      if not returns:
          return None
      returns = next(iter(returns.values()))
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.gates import DSRGate
from analysis_v2.evaluation.unified_types import GateContext


# ── helpers ──────────────────────────────────────────────

def _make_panel(
    n_dates: int = 10, n_symbols: int = 5, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create synthetic factor and returns panels with the same shape."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    symbols = [f"stock_{i}" for i in range(n_symbols)]
    factor = pd.DataFrame(
        rng.normal(0, 1, (n_dates, n_symbols)),
        index=dates,
        columns=symbols,
    )
    returns = pd.DataFrame(
        rng.normal(0, 0.02, (n_dates, n_symbols)),
        index=dates,
        columns=symbols,
    )
    return factor, returns


def _ctx(
    factor: pd.DataFrame | None = None,
    returns: pd.DataFrame | dict | None = None,
    close: pd.DataFrame | None = None,
    universe: str = "test",
) -> GateContext:
    """Build GateContext with required fields."""
    if close is None and factor is not None:
        close = factor
    return GateContext(
        factor_panel=factor,
        close_data=close,
        returns_panel=returns,
        universe=universe,
    )


# ── Tests ────────────────────────────────────────────────

class TestExtractICDictEdgeCases:
    """Test _extract_ic with the new dict-handling code path."""

    def test_empty_dict_returns_none(self):
        """Empty dict -> _extract_ic returns None (prevents crash)."""
        factor, _ = _make_panel()
        assert DSRGate._extract_ic(_ctx(factor=factor, returns={})) is None

    def test_single_period_dict_returns_array(self):
        """Single-entry dict -> IC is computed (valid array, possibly empty)."""
        factor, returns = _make_panel(n_symbols=20)
        result = DSRGate._extract_ic(
            _ctx(factor=factor, returns={1: returns})
        )
        assert result is not None
        assert isinstance(result, np.ndarray)

    def test_multi_period_dict_uses_first_period(self):
        """Multi-entry dict -> first period (by iteration) is used."""
        factor, returns = _make_panel(n_symbols=20)
        returns2 = pd.DataFrame(
            returns.values * 1.1,
            index=returns.index,
            columns=returns.columns,
        )
        result = DSRGate._extract_ic(
            _ctx(factor=factor, returns={5: returns2, 1: returns})
        )
        assert result is not None
        assert isinstance(result, np.ndarray)

    def test_dataframe_works_regression(self):
        """Plain DataFrame (not dict) still works (regression test)."""
        factor, returns = _make_panel(n_symbols=20)
        result = DSRGate._extract_ic(
            _ctx(factor=factor, returns=returns)
        )
        assert result is not None
        assert isinstance(result, np.ndarray)

    def test_none_factor_returns_none(self):
        """None factor -> returns None."""
        _, returns = _make_panel()
        assert (
            DSRGate._extract_ic(_ctx(factor=None, returns={1: returns}))
            is None
        )

    def test_none_returns_returns_none(self):
        """None returns -> returns None."""
        factor, _ = _make_panel()
        assert (
            DSRGate._extract_ic(_ctx(factor=factor, returns=None)) is None
        )

    def test_both_none_returns_none(self):
        """Both None -> returns None (no crash)."""
        assert (
            DSRGate._extract_ic(_ctx(factor=None, returns=None)) is None
        )

    def test_multi_period_invariant(self):
        """Same dict keys/values -> same result (deterministic)."""
        factor, returns_a = _make_panel(n_symbols=20)
        returns_b = returns_a.copy()
        np.testing.assert_array_equal(
            DSRGate._extract_ic(
                _ctx(factor=factor, returns={5: returns_a, 10: returns_b})
            ),
            DSRGate._extract_ic(
                _ctx(factor=factor, returns={5: returns_a, 10: returns_b})
            ),
        )


class TestEvaluateDictEdgeCases:
    """Test DSRGate.evaluate() with the new dict-handling code path.

    Note: the evaluate() method merges None + len<10 into a single
    branch returning evidence={"n_obs": 0|len}.  So we check for
    n_obs in evidence rather than "extract_ic_failed".
    """

    def test_empty_dict_returns_n_obs_zero(self):
        """Empty dict -> evaluate returns a SKIPPED GateResult with n_obs=0.

        Insufficient data to compute DSR is not the same as DSR being computed
        and failing — it's skipped (not counted as a blocking failure). See
        docs/design/eval-pipeline-coherence-design.md Phase 2.5.
        """
        factor, _ = _make_panel()
        gate = DSRGate()
        ctx = GateContext(
            factor_panel=factor,
            close_data=factor,
            returns_panel={},
            universe="csi500",
        )
        result = gate.evaluate(ctx)
        assert result is not None
        assert result.status == "SKIPPED"
        assert result.evidence.get("n_obs") == 0

    def test_single_period_evaluate_runs(self):
        """Single-entry dict -> evaluate runs without error."""
        factor, returns = _make_panel(n_dates=60, n_symbols=20, seed=99)
        gate = DSRGate()
        ctx = GateContext(
            factor_panel=factor,
            close_data=factor,
            returns_panel={1: returns},
            universe="csi500",
            config={"n_trials": 3},
        )
        result = gate.evaluate(ctx)
        assert result is not None
        assert isinstance(result.passed, bool)

    def test_multi_period_dict_evaluate(self):
        """Multi-entry dict -> evaluate works (first period used)."""
        factor, returns = _make_panel(n_dates=60, n_symbols=20, seed=99)
        gate = DSRGate()
        ctx = GateContext(
            factor_panel=factor,
            close_data=factor,
            returns_panel={1: returns, 5: returns * 1.1},
            universe="csi500",
            config={"n_trials": 3},
        )
        result = gate.evaluate(ctx)
        assert result is not None
        assert isinstance(result.passed, bool)

    def test_dataframe_evaluate_works_regression(self):
        """Plain DataFrame returns -> evaluate works (regression)."""
        factor, returns = _make_panel(n_dates=60, n_symbols=20, seed=99)
        gate = DSRGate()
        ctx = GateContext(
            factor_panel=factor,
            close_data=factor,
            returns_panel=returns,
            universe="csi500",
            config={"n_trials": 3},
        )
        result = gate.evaluate(ctx)
        assert result is not None
        assert isinstance(result.passed, bool)
