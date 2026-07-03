"""Tests for Strategy A family registration in the strategy registry.

Covers the new code path in backtesting/strategies/__init__.py:
  for _sname in sorted(STRATEGY_A_CONFIGS.keys()):
      _scls = globals().get(_sname)
      if _scls:
          strategy_registry.register(_scls)

We test two things:
  1. STRATEGY_A_CONFIGS is well-formed (no import chain dependency)
  2. After the strategies __init__ is imported, the registry contains them
"""

from __future__ import annotations

import pytest


class TestStrategyAConfigs:
    """Lightweight tests that only import strategy_a (no full chain)."""

    def test_configs_is_nonempty_dict(self):
        from analysis_v2.backtesting.strategies.strategy_a import (
            STRATEGY_A_CONFIGS,
        )
        assert isinstance(STRATEGY_A_CONFIGS, dict)
        assert len(STRATEGY_A_CONFIGS) > 0

    def test_each_config_has_weights(self):
        from analysis_v2.backtesting.strategies.strategy_a import (
            STRATEGY_A_CONFIGS,
        )
        for name, cfg in STRATEGY_A_CONFIGS.items():
            assert "weights" in cfg, f"{name} missing weights"
            assert isinstance(cfg["weights"], dict), f"{name}.weights not dict"
            assert len(cfg["weights"]) > 0, f"{name}.weights is empty"

    def test_weights_sum_to_one(self):
        from analysis_v2.backtesting.strategies.strategy_a import (
            STRATEGY_A_CONFIGS,
        )
        for name, cfg in STRATEGY_A_CONFIGS.items():
            w_sum = sum(cfg["weights"].values())
            assert abs(w_sum - 1.0) < 0.001, (
                f"{name} weights sum to {w_sum:.4f}, expected ~1.0"
            )

    def test_config_names_are_class_names(self):
        from analysis_v2.backtesting.strategies.strategy_a import (
            STRATEGY_A_CONFIGS,
            StrategyA_Base,
        )
        for name in STRATEGY_A_CONFIGS:
            cls = getattr(
                __import__(
                    "analysis_v2.backtesting.strategies.strategy_a",
                    fromlist=[name],
                ),
                name,
                None,
            )
            assert cls is not None, f"Class {name} not found in strategy_a"
            assert issubclass(cls, StrategyA_Base), (
                f"{name} is not a StrategyA_Base subclass"
            )

    def test_strategy_a_base_not_in_configs(self):
        """StrategyA_Base is abstract; it should NOT be in configs."""
        from analysis_v2.backtesting.strategies.strategy_a import (
            STRATEGY_A_CONFIGS,
        )
        assert "StrategyA_Base" not in STRATEGY_A_CONFIGS


class TestStrategyARegistry:
    """Tests that require the full strategies __init__ import chain.

    These tests are expensive because importing strategies.__init__
    triggers DuckDB / parquet data loading.
    """

    @pytest.mark.slow
    def test_all_configs_registered(self):
        """After full import, every config key matches a registered strategy."""
        from analysis_v2.backtesting.strategies import strategy_registry
        from analysis_v2.backtesting.strategies.strategy_a import (
            STRATEGY_A_CONFIGS,
        )

        registered_names = {m.name for m in strategy_registry.list_all()}
        config_names = set(STRATEGY_A_CONFIGS.keys())
        missing = config_names - registered_names
        assert not missing, f"Strategies not registered: {missing}"
        # Plus StrategyA_Base should NOT be registered
        assert "StrategyA_Base" not in registered_names

    @pytest.mark.slow
    def test_registration_count(self):
        """Registry contains at least all strategy_a configs."""
        from analysis_v2.backtesting.strategies import strategy_registry
        from analysis_v2.backtesting.strategies.strategy_a import (
            STRATEGY_A_CONFIGS,
        )

        registered = {m.name for m in strategy_registry.list_all()}
        for name in STRATEGY_A_CONFIGS:
            assert name in registered, (
                f"Config '{name}' not registered. "
                f"All: {sorted(registered)}"
            )
