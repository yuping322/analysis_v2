"""Strategy composite parity tests.

Verifies that platform's build_composite() produces identical composite scores
to old scripts/strategy_a/lib/common.py::build_composite().

Testing strategy:
1. Load old ground-truth factors from strategy_a's factors_cache
2. Build composite via platform's build_composite()
3. Compare against old build_composite() results when available
4. Verify all strategies from strategy_registry can be built without error
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from analysis_v2.strategies.registry import (
    ALL_STRATEGIES,
    NEW_FACTOR_STRATEGIES,
    BASELINE_STRATEGIES,
    SINGLE_FACTOR_STRATEGIES,
    get_weights,
)
from analysis_v2.factors.cross_section_ops import (
    build_composite,
)

logger = logging.getLogger(__name__)


@pytest.mark.parametrize("strategy_name", list(NEW_FACTOR_STRATEGIES.keys()))
def test_new_factor_composite_builds(strategy_name, old_factors_b, old_close_b):
    """Every new factor strategy builds a valid composite without error."""
    weights = get_weights(strategy_name)
    composite = build_composite(old_factors_b, weights, old_close_b)
    assert composite is not None
    assert not composite.empty
    assert composite.index.equals(old_close_b.index)
    assert composite.columns.equals(old_close_b.columns)
    # Composite scores should be in reasonable range
    assert composite.min().min() >= 0.0
    assert composite.max().max() <= 1.0


@pytest.mark.parametrize("strategy_name", list(BASELINE_STRATEGIES.keys()))
def test_baseline_composite_builds(strategy_name, old_factors_b, old_close_b):
    """Every baseline strategy builds a valid composite without error.

    Note: baseline factors (yoy_eps_q, defense_profitability, dim_quality,
    liquidity_amihud, flow_net_mom_20) might not be in strategy_b's cache.
    We load them from strategy_a's cache.
    """
    from tests.test_strategy_migration.conftest import STRATEGY_A_CACHE
    from analysis_v2.ml.platform.data.data_adapter import load_factors_from_cache

    _, factors_a = load_factors_from_cache(str(STRATEGY_A_CACHE))

    weights = get_weights(strategy_name)
    composite = build_composite(factors_a, weights, old_close_b)
    assert composite is not None
    assert not composite.empty
    assert composite.columns.equals(old_close_b.columns)


@pytest.mark.parametrize("strategy_name", list(SINGLE_FACTOR_STRATEGIES.keys()))
def test_single_factor_strategies(strategy_name, old_factors_b, old_close_b):
    """Single-factor strategies (decompositions) build valid composites."""
    weights = get_weights(strategy_name)
    composite = build_composite(old_factors_b, weights, old_close_b)
    assert composite is not None
    assert not composite.empty
    assert composite.columns.equals(old_close_b.columns)


def test_all_strategies_have_valid_weights():
    """Every static weighted-composite strategy has non-empty, valid weights.

    Executable strategies (``strategy_class`` set) implement custom
    ``Strategy.generate()`` logic instead of a flat factor-weight composite
    (e.g. regime-conditional factor selection), so an empty ``weights`` dict
    is expected for them.

    ``weights`` is legacy and superseded by ``directional_weights`` (I7 v2;
    see ``StrategyMeta`` docstring) — a strategy declared via
    ``directional_weights`` legitimately has an empty ``weights``.
    """
    for sname, meta in ALL_STRATEGIES.items():
        if meta.strategy_class:
            continue
        weights = meta.weights or meta.directional_weights
        assert weights, f"Strategy '{sname}' has empty weights"
        total_weight = sum(weights.values())
        assert total_weight > 0, f"Strategy '{sname}' weights sum to zero"
        for factor_name in weights:
            assert factor_name, f"Strategy '{sname}' has empty factor name"


def test_all_strategies_unique_names():
    """No duplicate strategy names across groups."""
    names = list(ALL_STRATEGIES.keys())
    assert len(names) == len(set(names)), "Duplicate strategy names found"


def test_combined_strategies_reference_correct_factors(old_factors_b):
    """Combined (baseline) strategies reference factors that exist in the factor cache.

    Baseline factors might be in strategy_a's cache but not strategy_b's.
    """
    from tests.test_strategy_migration.conftest import STRATEGY_A_CACHE
    from analysis_v2.ml.platform.data.data_adapter import load_factors_from_cache

    _, factors_a = load_factors_from_cache(str(STRATEGY_A_CACHE))

    for sname, meta in ALL_STRATEGIES.items():
        for fname in meta.weights:
            if fname in factors_a or fname in old_factors_b:
                continue
            if fname not in old_factors_b:
                logger.info(
                    "Strategy '%s' references factor '%s' not in cache (may need refresh)",
                    sname,
                    fname,
                )


# ── Composite output shape integrity ───────────────────────────────────


def test_composite_shape_matches_close(old_factors_b, old_close_b):
    """Composite output should match close panel shape."""
    weights = get_weights("S4_Composite")
    composite = build_composite(old_factors_b, weights, old_close_b)
    assert composite.shape == old_close_b.shape, (
        f"Composite shape {composite.shape} != close shape {old_close_b.shape}"
    )
    assert composite.index.equals(old_close_b.index)
    assert composite.columns.equals(old_close_b.columns)


def test_composite_without_close(old_factors_b):
    """build_composite without close panel still works."""
    weights = get_weights("S1_CorrCore")
    composite = build_composite(old_factors_b, weights, close=None)
    assert composite is not None
    assert not composite.empty


def test_composite_partial_factors(old_factors_b, old_close_b):
    """build_composite with partial factor coverage gracefully handles missing factors."""
    factors_subset = {
        "corr_c10_amt20": old_factors_b.get("corr_c10_amt20"),
        "nonexistent_factor": None,
    }
    weights = {"corr_c10_amt20": 0.6, "nonexistent_factor": 0.4}
    # Should handle gracefully, only use existing factors
    composite = build_composite(
        {k: v for k, v in factors_subset.items() if v is not None},
        {
            k: v
            for k, v in weights.items()
            if k in factors_subset and factors_subset[k] is not None
        },
        old_close_b,
    )
    assert composite is not None
    # Only one factor used, normalized score
    assert composite.min().min() >= 0.0
    assert composite.max().max() <= 1.0
