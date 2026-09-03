"""Regression test: a genuinely lookahead-biased factor must fail
certification.

Before this gate existed, run_pit_audit()/run_lookahead_audit() were fully
implemented, independently tested, but never wired into any Gate that
UnifiedEvaluator actually runs — a factor built directly from future
returns (the textbook lookahead-leak case) could still get a PASS
certificate and be written to the research ledger.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.evaluation.gates.lookahead_gate import LookaheadGate
from analysis_v2.evaluation.unified_types import GateContext


def _make_close(seed: int = 1, n: int = 300, n_stocks: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    cols = [f"S{i:03d}" for i in range(n_stocks)]
    return pd.DataFrame(
        100 * (1 + rng.normal(0, 0.01, size=(n, n_stocks))).cumprod(axis=0),
        index=dates,
        columns=cols,
    )


def _ctx(factor: pd.DataFrame, close: pd.DataFrame, name: str = "f1") -> GateContext:
    returns = close.pct_change(fill_method=None).shift(-1)
    return GateContext(
        factor_panel=factor,
        close_data=close,
        returns_panel={1: returns},
        universe="csi500",
        factor_name=name,
        config={"horizon": 1},
        cache={"expression": ""},
    )


def test_clean_noise_factor_passes():
    close = _make_close(seed=1)
    rng = np.random.default_rng(2)
    factor = pd.DataFrame(
        rng.normal(size=close.shape), index=close.index, columns=close.columns
    )
    gate = LookaheadGate()
    result = gate.evaluate(_ctx(factor, close))
    assert result.passed is True


def test_factor_built_from_future_returns_fails():
    """The textbook lookahead leak: the factor literally *is* the future
    return it's supposed to be predicting."""
    close = _make_close(seed=1)
    leaky_factor = close.pct_change(fill_method=None).shift(-1).fillna(0.0)

    gate = LookaheadGate()
    result = gate.evaluate(_ctx(leaky_factor, close, name="leaky"))

    assert result.passed is False
    assert result.evidence["pit_audit"]["pass_gate"] is False
    assert any(
        "future correlation" in r for r in result.evidence["pit_audit"]["failure_reasons"]
    )


def test_gate_is_blocking_by_default():
    gate = LookaheadGate()
    assert gate.severity == "blocking"


def test_registered_as_lookahead_gate():
    from analysis_v2.evaluation.gates import GateRegistry

    assert "lookahead" in GateRegistry.list()
