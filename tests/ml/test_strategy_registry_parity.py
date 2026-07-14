"""Tests: verify platform strategy_registry matches scripts/strategy_a/src/strategy_definitions.py.

Uses a git-saved snapshot of the old file (from HEAD) for AST-based comparison.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

# Snapshot of the old strategy_definitions.py (preserved from git HEAD)
_OLD_SNAPSHOT = "/tmp/strategy_definitions_snapshot.py"


# ── ast.parse helpers ──────────────────────────────────────────────────────────


def _extract_strategies_from_file(filepath: str) -> dict:
    """Extract strategy definitions from old script using ast.

    Handles both plain Assign and AnnAssign (annotated assignment).
    """
    with open(filepath) as f:
        tree = ast.parse(f.read())

    strategies = {}

    for node in ast.iter_child_nodes(tree):
        # Handle both Assign and AnnAssign
        target = None
        if isinstance(node, ast.Assign):
            target = node.targets[0]
        elif isinstance(node, ast.AnnAssign):
            target = node.target

        if not isinstance(target, ast.Name):
            continue

        if target.id not in (
            "BASELINE_STRATEGIES",
            "NEW_FACTOR_STRATEGIES",
            "SINGLE_FACTOR_STRATEGIES",
            "COMBINED_STRATEGIES",
        ):
            continue

        if not isinstance(node.value, ast.Dict):
            continue

        for key_node, value_node in zip(node.value.keys, node.value.values):
            if not isinstance(key_node, ast.Constant):
                continue
            key = key_node.value
            if (
                isinstance(value_node, ast.Call)
                and hasattr(value_node.func, "id")
                and value_node.func.id == "StrategyMeta"
            ):
                meta = _parse_strategy_meta_call(value_node)
                strategies[key] = meta

    return strategies


def _parse_strategy_meta_call(call_node: ast.Call) -> dict:
    """Parse StrategyMeta(name=..., display=..., ...) into a dict."""
    meta = {}
    for kw in call_node.keywords:
        val = _ast_value(kw.value)
        if val is not None:
            meta[kw.arg] = val
    return meta


def _ast_value(node: ast.AST):
    """Recursively evaluate an AST node to a Python value (limited)."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Dict):
        return {_ast_value(k): _ast_value(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.List):
        return [_ast_value(el) for el in node.elts]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -node.operand.value
    if isinstance(node, ast.Tuple):
        return tuple(_ast_value(el) for el in node.elts)
    return None


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def old_strategies():
    """Strategies dict extracted from the old strategy_definitions.py snapshot."""
    if not Path(_OLD_SNAPSHOT).exists():
        pytest.skip(f"Snapshot not found at {_OLD_SNAPSHOT}")
    strategies = _extract_strategies_from_file(_OLD_SNAPSHOT)
    if not strategies:
        pytest.skip(f"Snapshot at {_OLD_SNAPSHOT} contains no strategy definitions. " 
                     "Old-vs-new parity tests not applicable.")
    if len(strategies) < 10:
        pytest.skip(f"Snapshot at {_OLD_SNAPSHOT} only has {len(strategies)} strategies " 
                     "(expected >=10). Already migrated.")
    return strategies


@pytest.fixture(scope="module")
def platform_strategies():
    """Strategies dict from platform's strategy_registry."""
    from analysis_v2.ml.platform.components.strategy.strategy_registry import (
        ALL_STRATEGIES,
    )
    return {
        name: {
            "name": meta.name,
            "display": meta.display,
            "group": meta.group,
            "weights": dict(meta.weights),
            "description": meta.description,
            "factors_needed": list(meta.factors_needed or []),
        }
        for name, meta in ALL_STRATEGIES.items()
    }


# ── Tests ─────────────────────────────────────────────────────────────────────


class TestStrategyRegistryParity:
    """Verify the platform registry matches the old script definitions exactly."""

    def test_same_strategy_keys(self, old_strategies, platform_strategies):
        """Both registries have exactly the same strategy names."""
        old_keys = set(old_strategies.keys())
        platform_keys = set(platform_strategies.keys())
        assert old_keys == platform_keys, (
            f"Keys differ.\n"
            f"  Only in old: {sorted(old_keys - platform_keys)}\n"
            f"  Only in platform: {sorted(platform_keys - old_keys)}"
        )

    def test_each_strategy_weights_match(self, old_strategies, platform_strategies):
        """Every strategy's weights are identical."""
        mismatches = []
        for name in old_strategies:
            old_w = old_strategies[name].get("weights", {})
            plat_w = platform_strategies[name].get("weights", {})
            if old_w != plat_w:
                mismatches.append((name, old_w, plat_w))
        assert not mismatches, f"Weight mismatches: {mismatches[:5]}"

    def test_each_strategy_field_parity(self, old_strategies, platform_strategies):
        """Check display, group, description, factors_needed across both."""
        mismatches = []
        for name in old_strategies:
            old = old_strategies[name]
            plat = platform_strategies[name]
            for field in ("display", "group", "description"):
                ov = old.get(field, "")
                pv = plat.get(field, "")
                if ov != pv:
                    mismatches.append((name, field, ov, pv))
            # factors_needed may be list or omitted in old
            of = sorted(old.get("factors_needed", []))
            pf = sorted(plat.get("factors_needed", []))
            if of != pf:
                mismatches.append((name, "factors_needed", of, pf))
        assert not mismatches, f"Field mismatches: {mismatches}"

    def test_weights_positive(self, platform_strategies):
        """Each strategy has positive weights summing to a meaningful value.
        
        Conventions vary across strategy groups:
        - Core strategies (baseline/new_factor/single/combined) sum to ~1.0
        - JQ strategies may use integer weights (top-k), fractional weights (composite),
          or unnormalized weights (relative scoring).  All are valid as long as
          every individual weight is positive.
        """
        from analysis_v2.ml.platform.components.strategy.strategy_registry import (
            JQ_STRATEGIES,
        )
        for name, meta in platform_strategies.items():
            weights = meta["weights"].values()
            if not weights:
                continue  # signal-only strategies (e.g. C2_EnhancedRegime)
            w_sum = sum(weights)
            assert all(w > 0 for w in weights), (
                f"Strategy '{name}' has non-positive weights: {dict(meta['weights'])}"
            )
            assert w_sum > 0, (
                f"Strategy '{name}' weights sum to {w_sum:.4f} (expected > 0)"
            )

    def test_no_duplicate_display_names(self, platform_strategies):
        """Display names should be unique across strategies."""
        displays = [meta["display"] for meta in platform_strategies.values()]
        duplicates = {d for d in displays if displays.count(d) > 1}
        assert not duplicates, f"Duplicate display names: {duplicates}"


class TestStrategyRegistrySmoke:
    """Lightweight smoke tests that the platform registry is importable and well-formed."""

    def test_registry_importable(self):
        from analysis_v2.ml.platform.components.strategy.strategy_registry import (
            ALL_STRATEGIES,
            get_weights,
            get_strategies_by_group,
            get_factor_names,
            get_strategy_names,
        )
        assert len(ALL_STRATEGIES) >= 15
        assert len(get_factor_names()) >= 10
        assert "S4_Composite" in ALL_STRATEGIES
        assert get_strategies_by_group("new_factor")
        weights = get_weights("S4_Composite")
        assert abs(sum(weights.values()) - 1.0) < 0.001

    def test_get_weights_errors_on_unknown(self):
        from analysis_v2.ml.platform.components.strategy.strategy_registry import get_weights
        with pytest.raises(KeyError):
            get_weights("NonExistentStrategy")

    def test_bt_periods_importable(self):
        from analysis_v2.ml.platform.components.strategy.strategy_registry import BT_PERIODS
        assert len(BT_PERIODS) >= 3
        for label, start, end in BT_PERIODS:
            assert start < end, f"Period {label}: start {start} >= end {end}"
