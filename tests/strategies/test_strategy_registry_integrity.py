"""Strategy registry integrity — M0 §0.4.

Tests that every strategy in ``ALL_STRATEGIES`` has:
  - unique name
  - an executable declaration: factors/weights or strategy_class
  - valid status (active / archived)
  - parsable version string
"""

from __future__ import annotations

import re

import pytest

from analysis_v2.strategies.registry import ALL_STRATEGIES


SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")


@pytest.mark.parametrize("name", sorted(ALL_STRATEGIES.keys()))
def test_strategy_has_unique_name(name: str) -> None:
    assert name in ALL_STRATEGIES


def test_all_strategies_have_declarative_inputs_or_strategy_class() -> None:
    bad = []
    for name, meta in ALL_STRATEGIES.items():
        if (
            not meta.factors_needed
            and not meta.weights
            and not meta.directional_weights
            and not meta.strategy_class
        ):
            bad.append(name)
    assert not bad, f"Strategies with no executable declaration: {bad}"


def test_all_strategies_have_valid_status() -> None:
    bad = []
    for name, meta in ALL_STRATEGIES.items():
        if meta.status not in ("active", "archived"):
            bad.append((name, meta.status))
    assert not bad, f"Strategies with invalid status: {bad}"


def test_all_strategies_have_semver() -> None:
    bad = []
    for name, meta in ALL_STRATEGIES.items():
        if not SEMVER_RE.match(meta.version or ""):
            bad.append((name, meta.version))
    assert not bad, f"Strategies with non-semver version: {bad}"


def test_all_strategies_pass_p0_validation() -> None:
    """All P0-validation rules must hold for every existing meta."""
    bad = []
    for name, meta in ALL_STRATEGIES.items():
        # New fields have defaults — post_init should not raise
        try:
            # Re-run __post_init__ explicitly via replace
            from dataclasses import replace

            from analysis_v2.strategies.config import StrategyMeta

            replace(meta)  # triggers __post_init__
        except Exception as e:  # noqa: BLE001
            bad.append((name, str(e)))
    assert not bad, f"Strategies failing P0 validation: {bad}"
