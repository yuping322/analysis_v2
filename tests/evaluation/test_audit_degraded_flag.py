"""Regression test: a failed Ledger.append() must be visible on the
resulting FactorCertificate, not just a log line.

A prior implementation caught the exception and only logged a warning —
the certificate itself looked identical to one that had recorded
successfully, so DSR's later `ledger.count()` reads silently undercount by
one with no trace on the certificate that this happened.
"""

from __future__ import annotations

from unittest import mock

import numpy as np
import pandas as pd
import pytest

import analysis_v2.backtesting  # registers backtest_hooks (import for side effect)
from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig


@pytest.fixture
def evaluator():
    return UnifiedEvaluator(
        config=UnifiedConfig(do_backtest=False, enabled_gates=[], export_html=False)
    )


def _spec(seed: int = 1) -> tuple[FactorSpec, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-01", periods=60)
    cols = [f"S{i:03d}" for i in range(15)]
    close = pd.DataFrame(
        100 * (1 + rng.normal(0, 0.01, size=(60, 15))).cumprod(axis=0),
        index=dates,
        columns=cols,
    )
    factor = pd.DataFrame(rng.normal(size=(60, 15)), index=dates, columns=cols)
    return FactorSpec(name="f1", panel=factor, horizon=1), close


def test_ledger_failure_sets_audit_degraded(evaluator):
    spec, close = _spec()
    with mock.patch(
        "analysis_v2.evaluation.statistics.audit.ledger.Ledger.append",
        side_effect=OSError("disk full"),
    ):
        cert = evaluator.evaluate(spec, close_data=close, record=True)

    assert cert.audit_degraded is True
    assert any("ledger append failed" in w for w in cert.warnings)
    assert cert.ledger_hash is None


def test_successful_ledger_write_does_not_set_audit_degraded(evaluator):
    spec, close = _spec()
    with mock.patch(
        "analysis_v2.evaluation.statistics.audit.ledger.Ledger.append",
        return_value="deadbeef",
    ):
        cert = evaluator.evaluate(spec, close_data=close, record=True)

    assert cert.audit_degraded is False
    assert cert.ledger_hash == "deadbeef"
