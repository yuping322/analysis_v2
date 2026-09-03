"""Regression test: DSRGate's n_trials must not be silently hard-capped.

A prior implementation always did `n_trials = min(n_trials, 2000)` — a
long-running research program that has genuinely evaluated more than 2000
candidates (a real, ledger-backed count) would have its multiple-testing
correction stop scaling with the true search-space size right when it
matters most. The cap is now opt-in via max_n_trials (default: uncapped).
"""

from __future__ import annotations

from unittest import mock

import numpy as np
import pandas as pd

from analysis_v2.evaluation.gates.dsr_gate import DSRGate
from analysis_v2.evaluation.unified_types import GateContext


def _make_ctx(n_dates: int = 60, n_symbols: int = 20, seed: int = 1) -> GateContext:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-01", periods=n_dates)
    cols = [f"S{i:03d}" for i in range(n_symbols)]
    factor = pd.DataFrame(rng.normal(size=(n_dates, n_symbols)), index=dates, columns=cols)
    returns = pd.DataFrame(
        rng.normal(scale=0.02, size=(n_dates, n_symbols)), index=dates, columns=cols
    )
    return GateContext(
        factor_panel=factor,
        close_data=pd.DataFrame(),
        returns_panel={1: returns},
        universe="csi500",
        factor_name="f1",
        config={"horizon": 1},
        cache={},
    )


def test_default_does_not_cap_n_trials_at_2000():
    gate = DSRGate()
    ctx = _make_ctx()
    with mock.patch(
        "analysis_v2.evaluation.statistics.audit.ledger.Ledger.count",
        return_value=5000,
    ):
        result = gate.evaluate(ctx)
    assert result.evidence["n_trials"] == 5000


def test_explicit_max_n_trials_still_caps():
    gate = DSRGate(max_n_trials=100)
    ctx = _make_ctx()
    with mock.patch(
        "analysis_v2.evaluation.statistics.audit.ledger.Ledger.count",
        return_value=5000,
    ):
        result = gate.evaluate(ctx)
    assert result.evidence["n_trials"] == 100


def test_n_trials_below_cap_is_unaffected():
    gate = DSRGate(max_n_trials=2000)
    ctx = _make_ctx()
    with mock.patch(
        "analysis_v2.evaluation.statistics.audit.ledger.Ledger.count",
        return_value=42,
    ):
        result = gate.evaluate(ctx)
    assert result.evidence["n_trials"] == 42
