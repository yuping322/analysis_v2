"""Strategy registry consistency tests.

Verifies the strategy_registry module matches strategy_definitions.py
in content, structure, and helper function behavior.
"""

from __future__ import annotations

import pytest

from analysis_v2.strategies.registry import (
    ALL_STRATEGIES,
    PRODUCTION_STRATEGIES,
    JQ_STRATEGIES,
    BASELINE_STRATEGIES,
    BT_PERIODS,
    COMBINED_STRATEGIES,
    FUSION_STRATEGIES,
    LEGACY_STRATEGIES,
    MIGRATED_JQ_STRATEGIES,
    NEW_FACTOR_STRATEGIES,
    SINGLE_FACTOR_STRATEGIES,
    get_factor_names,
    get_strategies_by_group,
    get_strategy_display,
    get_strategy_group,
    get_strategy_names,
    get_weights,
)
from analysis_v2.strategies.config import StrategyMeta
from analysis_v2.strategies.etf_rotation import ETF_ROTATION_STRATEGIES


# ═══════════════════════════════════════════════════════════════════════
#  Structural consistency
# ═══════════════════════════════════════════════════════════════════════


def test_all_strategies_merged():
    """ALL_STRATEGIES contains all strategies from all sub-groups."""
    from analysis_v2.strategies.jq.migrated import MIGRATED_JQ_STRATEGIES
    from analysis_v2.strategies.jq.original import JQ_STRATEGIES

    groups = (
        BASELINE_STRATEGIES,
        NEW_FACTOR_STRATEGIES,
        SINGLE_FACTOR_STRATEGIES,
        COMBINED_STRATEGIES,
        PRODUCTION_STRATEGIES,
        JQ_STRATEGIES,
        MIGRATED_JQ_STRATEGIES,
        LEGACY_STRATEGIES,
        ETF_ROTATION_STRATEGIES,
        FUSION_STRATEGIES,
    )
    for group in groups:
        assert set(group).issubset(ALL_STRATEGIES)


def test_no_overlap_between_groups():
    """No strategy name appears in more than one sub-group."""
    names = set()
    for group in [
        BASELINE_STRATEGIES,
        NEW_FACTOR_STRATEGIES,
        SINGLE_FACTOR_STRATEGIES,
        COMBINED_STRATEGIES,
        PRODUCTION_STRATEGIES,
        JQ_STRATEGIES,
        MIGRATED_JQ_STRATEGIES,
        LEGACY_STRATEGIES,
        ETF_ROTATION_STRATEGIES,
        FUSION_STRATEGIES,
    ]:
        for name in group:
            assert name not in names, f"Duplicate strategy name: {name}"
            names.add(name)


def test_all_strategies_have_strategy_meta():
    """Every entry in ALL_STRATEGIES is a StrategyMeta instance."""
    for name, meta in ALL_STRATEGIES.items():
        assert isinstance(meta, StrategyMeta), (
            f"Strategy '{name}' is {type(meta)}, expected StrategyMeta"
        )


def test_all_strategies_have_positive_weights():
    """Every strategy has at least one positive weight. (Skip signal-only strategies that have no factors.)"""
    for name, meta in ALL_STRATEGIES.items():
        if not meta.weights:
            continue  # signal-only strategies (e.g. C2_EnhancedRegime) have no factor weights
        assert len(meta.weights) > 0, f"Strategy '{name}' has no weights"
        assert all(w > 0 for w in meta.weights.values()), (
            f"Strategy '{name}' has non-positive weight"
        )


def test_weights_sum_approx_one():
    """Most strategies' weights sum to 1.0 (some baseline strategies have slight rounding)."""
    for name, meta in ALL_STRATEGIES.items():
        if name in PRODUCTION_STRATEGIES or name in JQ_STRATEGIES:
            continue  # Production/JQ strategies use raw (non-normalized) ensemble weights
        if not meta.weights:
            continue  # New-factor strategies store weights in directional_weights, skip sum check
        total = sum(meta.weights.values())
        assert abs(total - 1.0) < 1e-4, (
            f"Strategy '{name}' weights sum to {total:.4f}, expected ~1.0"
        )


# ═══════════════════════════════════════════════════════════════════════
#  Factor name coverage
# ═══════════════════════════════════════════════════════════════════════


def test_get_factor_names_includes_all():
    """get_factor_names() returns every factor referenced by any strategy."""
    names = get_factor_names()
    # Required factors that should appear somewhere
    for required in [
        "yoy_eps_q",
        "defense_profitability",
        "dim_quality",
        "liquidity_amihud",
        "flow_net_mom_20",
        "corr_c10_amt20",
        "val_pb_amt_corr",
        "xa_qvix500_mom10_amt_corr",
        "corr_c10_only",
        "corr_c10_vol60",
        "val_pb_corr_only",
        "llr_low_corr_amt",
        "v34a_simple",
    ]:
        assert required in names, (
            f"Required factor '{required}' not in get_factor_names()"
        )


def test_get_factor_names_unique():
    """get_factor_names() returns unique factor names."""
    names = get_factor_names()
    assert len(names) == len(set(names)), "Duplicate factor names in get_factor_names()"


# ═══════════════════════════════════════════════════════════════════════
#  Group helpers
# ═══════════════════════════════════════════════════════════════════════


def test_get_strategies_by_group_baseline():
    """get_strategies_by_group('baseline') includes all BASELINE strategies plus COMBINED."""
    baseline = get_strategies_by_group("baseline")
    for name in BASELINE_STRATEGIES:
        assert name in baseline, (
            f"Missing BASELINE strategy '{name}' in group 'baseline'"
        )
    for name in COMBINED_STRATEGIES:
        assert name in baseline, (
            f"Missing COMBINED strategy '{name}' in group 'baseline'"
        )
    for name in NEW_FACTOR_STRATEGIES:
        assert name not in baseline, (
            f"NEW_FACTOR strategy '{name}' should not be in group 'baseline'"
        )


def test_get_strategies_by_group_new_factor():
    """get_strategies_by_group('new_factor') includes all NEW_FACTOR strategies."""
    strategies = get_strategies_by_group("new_factor")
    for name in NEW_FACTOR_STRATEGIES:
        assert name in strategies, f"Missing NEW_FACTOR strategy '{name}'"


def test_get_strategies_by_group_single():
    """get_strategies_by_group('single') includes all SINGLE_FACTOR strategies."""
    strategies = get_strategies_by_group("single")
    for name in SINGLE_FACTOR_STRATEGIES:
        assert name in strategies, f"Missing SINGLE_FACTOR strategy '{name}'"


# ═══════════════════════════════════════════════════════════════════════
#  Lookup helpers
# ═══════════════════════════════════════════════════════════════════════


def test_get_weights_known():
    """get_weights returns correct weights for known strategies."""
    w = ALL_STRATEGIES["S4_Composite"].directional_weights
    assert w["corr_c10_amt20"] == 0.40
    assert w["val_pb_amt_corr"] == 0.35
    assert w["xa_qvix500_mom10_amt_corr"] == 0.20
    assert w["llr_low_corr_amt"] == 0.05

    w = get_weights("S1_YoyOnly")
    assert w["yoy_eps_q"] == 1.0


def test_get_weights_unknown():
    """get_weights raises KeyError for unknown strategies."""
    with pytest.raises(KeyError):
        get_weights("NonExistent")


def test_get_strategy_group_known():
    """get_strategy_group returns correct group for known strategies."""
    assert get_strategy_group("S4_Composite") == "new_factor"
    assert get_strategy_group("S8_GrowthDefense") == "baseline"
    assert get_strategy_group("F1_CorrOnly") == "single"


def test_get_strategy_display():
    """get_strategy_display returns display names."""
    assert get_strategy_display("S4_Composite") == "综合多因子"
    assert get_strategy_display("S8_GrowthDefense") == "增长防御"
    # Unknown name returns the name itself
    assert get_strategy_display("NonExistent") == "NonExistent"


# ═══════════════════════════════════════════════════════════════════════
#  Strategy name uniqueness
# ═══════════════════════════════════════════════════════════════════════


def test_strategy_names_unique():
    """All strategy names are unique."""
    names = get_strategy_names()
    assert len(names) == len(set(names)), "Duplicate strategy names"


def test_get_strategy_names_sorted():
    """get_strategy_names() returns alphabetically sorted."""
    names = get_strategy_names()
    assert names == sorted(names), "Strategy names not sorted"


# ═══════════════════════════════════════════════════════════════════════
#  BT_PERIODS
# ═══════════════════════════════════════════════════════════════════════


def test_bt_periods_structure():
    """BT_PERIODS contains (label, start, end) tuples with valid dates."""
    assert len(BT_PERIODS) >= 3, "At least 3 periods expected"
    for label, start, end in BT_PERIODS:
        assert isinstance(label, str), f"Period label is not string: {label}"
        assert "T" not in start and "T" not in end, (
            f"Dates should be date-only, got {start}, {end}"
        )


def test_bt_periods_chronological():
    """BT_PERIODS are sorted chronologically."""
    from datetime import date

    dates = []
    for _, start, _ in BT_PERIODS:
        parts = start.split("-")
        dates.append(date(int(parts[0]), int(parts[1]), int(parts[2])))
    assert dates == sorted(dates), "BT_PERIODS not chronologically sorted"


# ═══════════════════════════════════════════════════════════════════════
#  Strategy definition completeness
# ═══════════════════════════════════════════════════════════════════════


def test_factors_needed_in_factors_needed():
    """Every factor listed in factors_needed is also in the strategy's weights or directional_weights."""
    for name, meta in ALL_STRATEGIES.items():
        if meta.strategy_class:
            continue  # executable strategies may use a broader runtime feature set
        weight_src = meta.weights or meta.directional_weights
        if not weight_src:
            continue  # executable strategies can resolve factors dynamically
        for fname in meta.factors_needed:
            assert fname in weight_src, (
                f"Strategy '{name}' has factor '{fname}' in factors_needed "
                f"but not in weights"
            )
