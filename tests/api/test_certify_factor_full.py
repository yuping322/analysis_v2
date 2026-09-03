"""Regression test for api.certify_factor_full — the real, complete
certification verdict that api.certify_factor (OOS-only, contract-locked)
deliberately does not provide.

Before this existed, api/__init__.py never referenced UnifiedEvaluator at
all: certify_factor's docstring claimed to be "the authoritative pass/fail
gate for a factor" while only running one of ~8 gates UnifiedEvaluator
actually runs, and there was no facade entry point that ran the complete
gate suite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import analysis_v2.backtesting  # registers backtest_hooks (import for side effect)
from analysis_v2.api import certify_factor_full, do


def _panels(seed: int = 1, n: int = 200, n_stocks: int = 20):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-01", periods=n)
    cols = [f"S{i:03d}" for i in range(n_stocks)]
    close = pd.DataFrame(
        100 * (1 + rng.normal(0, 0.01, size=(n, n_stocks))).cumprod(axis=0),
        index=dates,
        columns=cols,
    )
    factor = pd.DataFrame(rng.normal(size=(n, n_stocks)), index=dates, columns=cols)
    return factor, close


def test_certify_factor_full_runs_multiple_gates_not_just_oos():
    factor, close = _panels()
    result = certify_factor_full(factor, close, name="f1", record=False)

    assert result["status"] in {"PASS", "WEAK", "FAIL"}
    assert "gates" in result
    # The whole point: more than just an OOS check ran.
    assert len(result["gates"]) > 1
    assert "quality_gate" in result["gates"]


def test_certify_factor_full_reachable_via_do_dispatcher():
    factor, close = _panels(seed=2)
    result = do("certify_factor_full", factor=factor, close=close, name="f2")
    assert result["status"] in {"PASS", "WEAK", "FAIL"}


def test_certify_factor_full_record_false_by_default_does_not_write_ledger():
    from unittest import mock

    factor, close = _panels(seed=3)
    with mock.patch(
        "analysis_v2.evaluation.statistics.audit.ledger.Ledger.append"
    ) as mocked_append:
        certify_factor_full(factor, close, name="f3")
    assert not mocked_append.called
