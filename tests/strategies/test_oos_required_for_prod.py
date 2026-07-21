"""CI guard: no strategy may be "ready" without a valid OOS certificate.

This test is the enforcement counterpart of
:class:`analysis_v2.strategies.risk.oos_deploy_gate.OOSDeployGate`.

It runs at CI/gate time and asserts that every strategy whose
production_status resolves to ``"ready"`` has a corresponding certificate
JSON under ``data_cache/strategy_certificates/<name>.json`` that satisfies
the gate thresholds. Strategies that only exist in registry but have not
been through the deploy gate are skipped.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from analysis_v2.strategies.config import (
    PRODUCTION_STATUS_READY,
    get_production_status,
)
from analysis_v2.strategies.registry import ALL_STRATEGIES
from analysis_v2.strategies.risk.oos_deploy_gate import OOSDeployGate


@pytest.fixture(scope="module")
def deploy_gate():
    return OOSDeployGate(
        certificate_dir=Path("data_cache/strategy_certificates"),
        auto_demote=False,  # CI should not mutate registry at test time.
    )


def test_no_ready_strategy_without_valid_certificate(deploy_gate):
    """Every "ready" strategy must pass the OOS deploy gate.

    A failure here means one of:
    - The certificate file is missing (never generated).
    - The certificate JSON is malformed or stale.
    - The strategy's OOS Sharpe / decay / direction / windows don't meet
      the gate thresholds.

    To fix: run ``analysis-v2 strategy certify <name>`` and ensure the
    certificate JSON lands under ``data_cache/strategy_certificates/``.
    """
    ready_names = [
        name for name, meta in ALL_STRATEGIES.items()
        if get_production_status(meta) == PRODUCTION_STATUS_READY
    ]

    if not ready_names:
        # No ready strategies → guard passes vacuously.
        # This is acceptable in dev; production deploys should have at
        # least one ready strategy AND a matching certificate.
        return

    failures: list[str] = []
    for name in sorted(ready_names):
        meta = ALL_STRATEGIES[name]
        result = deploy_gate.check(meta)
        if not result.passed:
            failures.append(
                f"{name}: " + "; ".join(result.failures)
            )
        elif result.cert is None:
            failures.append(f"{name}: certificate parsed but cert field is None")

    assert not failures, (
        "The following strategies are marked 'ready' but fail the OOS "
        "deploy gate. Generate certificates with "
        "'analysis-v2 strategy certify <name>'.\n\n"
        + "\n".join(failures)
    )
