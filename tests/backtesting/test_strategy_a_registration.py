"""Tests for Strategy A family configuration integrity.

Uses ast.parse to extract STRATEGY_A_CONFIGS directly from the source file,
avoiding the heavy import chain (backtesting → strategies → duckdb).

For registration tests that need the actual registry, see the @pytest.mark.slow
tests below — they require a full import of analysis_v2.backtesting.strategies.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_SOURCE_FILE = (
    Path(__file__).resolve().parents[2]
    / "analysis_v2"
    / "backtesting"
    / "strategies"
    / "strategy_a.py"
)


def _extract_configs_from_source() -> dict:
    """Parse STRATEGY_A_CONFIGS from source using ast (no import)."""
    source = _SOURCE_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
            if isinstance(target, ast.Name) and target.id == "STRATEGY_A_CONFIGS":
                return ast.literal_eval(node.value)
    raise RuntimeError("STRATEGY_A_CONFIGS not found in source")



class TestStrategyAConfigs:
    """Lightweight tests using ast.parse — no imports, instant."""

    @pytest.fixture(scope="class")
    def configs(self):
        return _extract_configs_from_source()

    def test_configs_is_nonempty_dict(self, configs):
        assert isinstance(configs, dict)
        assert len(configs) > 0

    def test_each_config_has_weights(self, configs):
        for name, cfg in configs.items():
            assert "weights" in cfg, f"{name} missing weights"
            assert isinstance(cfg["weights"], dict), f"{name}.weights not dict"
            assert len(cfg["weights"]) > 0, f"{name}.weights is empty"

    def test_weights_sum_to_one(self, configs):
        for name, cfg in configs.items():
            w_sum = sum(cfg["weights"].values())
            assert abs(w_sum - 1.0) < 0.001, (
                f"{name} weights sum to {w_sum:.4f}, expected ~1.0"
            )

    def test_config_names_follow_convention(self, configs):
        """Config names must follow convention: S<number>_<DescriptiveName>."""
        import re as _re
        seen = set()
        for name in configs:
            assert _re.match(r'^S\d+_[A-Z][a-zA-Z0-9]*$', name), (
                f"Config key '{name}' does not follow S<N>_<Name> convention"
            )
            assert name not in seen, f"Duplicate config key: {name}"
            seen.add(name)

    def test_strategy_a_base_not_in_configs(self, configs):
        """StrategyA_Base is abstract; it should NOT be in configs."""
        assert "StrategyA_Base" not in configs


class TestStrategyARegistry:
    """Tests that require the full strategies __init__ import chain.

    These tests are expensive because importing strategies.__init__
    triggers DuckDB / parquet data loading.
    """

    @pytest.mark.flaky(reruns=2, reruns_delay=10)
    @pytest.mark.slow
    def test_all_configs_registered(self):
        """After full import, every config key matches a registered strategy."""
        from analysis_v2.backtesting.strategies import strategy_registry

        configs = _extract_configs_from_source()
        registered_names = {m.name for m in strategy_registry.list_all()}
        config_names = set(configs.keys())
        missing = config_names - registered_names
        assert not missing, f"Strategies not registered: {missing}"
        # Plus StrategyA_Base should NOT be registered
        assert "StrategyA_Base" not in registered_names

    @pytest.mark.flaky(reruns=2, reruns_delay=10)
    @pytest.mark.slow
    def test_registration_count(self):
        """Registry contains at least all strategy_a configs."""
        from analysis_v2.backtesting.strategies import strategy_registry

        configs = _extract_configs_from_source()
        registered = {m.name for m in strategy_registry.list_all()}
        for name in configs:
            assert name in registered, (
                f"Config '{name}' not registered. "
                f"All: {sorted(registered)}"
            )
