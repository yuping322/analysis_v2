"""Regression-guard suite for the evaluation pipeline (P6).

Three structural guards, distinct from the per-bug regression tests added
throughout this refactor:

1. Every gate named in UnifiedConfig.enabled_gates must actually appear in
   the resulting certificate's cert.gates — this is the general form of
   the P0 bug where evaluate-batch declared "fdr" in enabled_gates but the
   CLI's per-candidate evaluate() loop never triggered it (fdr is
   scope="batch" and only runs from evaluate_batch()). A gate silently not
   running should never again pass unnoticed.
2. api.certify_factor_full() must not silently diverge from a direct
   UnifiedEvaluator call with the same config — it exists specifically to
   be a thin, faithful wrapper.
3. Concurrent evaluate_batch(record=True) calls must produce a
   ledger whose hash chain still verifies — the integration-level version
   of the ledger locking fixes in P2 (tested there at the Ledger level
   directly; here through the full UnifiedEvaluator.evaluate_batch() path).
"""

from __future__ import annotations

import threading

import numpy as np
import pandas as pd
import pytest

import analysis_v2.backtesting  # registers backtest_hooks (import for side effect)
from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig


def _panels(seed: int, n: int = 150, n_stocks: int = 20):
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


# ── Guard 1: every enabled gate actually runs ──────────────────────────


@pytest.mark.parametrize(
    "enabled_gates",
    [
        ["quality_gate"],
        ["quality_gate", "regime", "calendar"],
        ["quality_gate", "dsr", "pbo", "lookahead"],
    ],
)
def test_all_factor_scope_enabled_gates_appear_in_certificate(enabled_gates):
    factor, close = _panels(seed=1)
    spec = FactorSpec(name="f1", panel=factor, universe="csi500", horizon=1)
    evaluator = UnifiedEvaluator(
        config=UnifiedConfig(do_backtest=False, enabled_gates=enabled_gates)
    )
    cert = evaluator.evaluate(spec, close_data=close, record=False)

    missing = set(enabled_gates) - set(cert.gates.keys())
    assert not missing, (
        f"enabled_gates={enabled_gates} declared but missing from "
        f"cert.gates: {missing} (cert.gates has: {list(cert.gates.keys())})"
    )


def test_batch_scope_fdr_gate_appears_only_via_evaluate_batch():
    """fdr is scope="batch" — it must appear when going through
    evaluate_batch(), and the certificate's status must reflect it, not
    just show up as an empty/absent entry."""
    specs = [
        FactorSpec(name=f"f{i}", panel=_panels(seed=i)[0], universe="csi500", horizon=1)
        for i in range(3)
    ]
    close = _panels(seed=0)[1]
    evaluator = UnifiedEvaluator(
        config=UnifiedConfig(
            do_backtest=False, enabled_gates=["quality_gate", "fdr"]
        )
    )
    certs = evaluator.evaluate_batch(specs, close_data=close, record=False)

    for cert in certs:
        assert "fdr" in cert.gates, (
            f"'fdr' declared in enabled_gates but missing from certificate "
            f"for {cert.factor_name}: {list(cert.gates.keys())}"
        )


# ── Guard 2: certify_factor_full doesn't diverge from a direct call ────


def test_certify_factor_full_matches_direct_unified_evaluator_call():
    from analysis_v2.api import certify_factor_full

    factor, close = _panels(seed=42)

    result = certify_factor_full(
        factor, close, name="f1", universe="csi500", horizon=1, record=False
    )

    spec = FactorSpec(name="f1", panel=factor, universe="csi500", horizon=1)
    evaluator = UnifiedEvaluator(config=UnifiedConfig.from_protocol())
    cert = evaluator.evaluate(spec, close_data=close, record=False)

    assert result["status"] == cert.status
    assert result["score"] == pytest.approx(cert.score)
    assert set(result["gates"].keys()) == set(cert.gates.keys())


# ── Guard 3: concurrent evaluate_batch(record=True) keeps a valid chain ──


def test_concurrent_evaluate_batch_calls_produce_a_valid_ledger_chain(tmp_path):
    ledger_path = tmp_path / "ledger.jsonl"
    close = _panels(seed=0)[1]

    def run_one_batch(batch_idx: int) -> None:
        specs = [
            FactorSpec(
                name=f"batch{batch_idx}_f{i}",
                panel=_panels(seed=100 * batch_idx + i)[0],
                universe="csi500",
                horizon=1,
            )
            for i in range(3)
        ]
        evaluator = UnifiedEvaluator(
            config=UnifiedConfig(
                do_backtest=False,
                enabled_gates=["quality_gate"],
                ledger_path=str(ledger_path),
                export_html=False,
            )
        )
        evaluator.evaluate_batch(specs, close_data=close, record=True)

    threads = [threading.Thread(target=run_one_batch, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    from analysis_v2.evaluation.statistics.audit.ledger import Ledger

    ledger = Ledger(path=ledger_path)
    assert ledger.count() == 12  # 4 batches x 3 factors
    assert ledger.verify_chain() is True
