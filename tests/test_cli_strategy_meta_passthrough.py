"""Foundation audit E1 — CLI must not flatten StrategyMeta to weight dicts.

Declarative strategies carry ``directional_weights``; flattening via
``.weights`` drops them and compare_all would skip the strategy with
coverage 0. The CLI passes metas through unflattened; proxy dicts
(LEGACY_WEIGHTS / PRODUCTION_WEIGHT_OVERRIDES) remain plain dicts.
"""

from __future__ import annotations

from analysis_v2.cli_commands.strategy_commands import (
    LEGACY_WEIGHTS,
    PRODUCTION_WEIGHT_OVERRIDES,
    _collect_strategies,
)
from analysis_v2.strategies.config import StrategyMeta


def test_collect_by_names_passes_meta_unflattened() -> None:
    collected = _collect_strategies([], names=["S1_CorrCore"])
    meta = collected["S1_CorrCore"]
    assert isinstance(meta, StrategyMeta)
    assert meta.directional_weights, "directional_weights must survive collection"


def test_collect_new_factor_group_keeps_directional() -> None:
    collected = _collect_strategies(["new_factor"])
    assert collected, "new_factor group must not be empty"
    directional = [
        m
        for m in collected.values()
        if isinstance(m, StrategyMeta) and m.directional_weights
    ]
    assert directional, "declarative strategies were flattened away"


def test_collect_proxy_dicts_stay_dicts() -> None:
    legacy_name = next(iter(LEGACY_WEIGHTS))
    collected = _collect_strategies([], names=[legacy_name])
    assert isinstance(collected[legacy_name], dict)

    prod = _collect_strategies(["production"])
    for name in PRODUCTION_WEIGHT_OVERRIDES:
        if name in prod:
            assert isinstance(prod[name], dict)
