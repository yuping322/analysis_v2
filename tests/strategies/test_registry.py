"""Tests for strategy registry."""
import pytest

from analysis_v2.strategies.registry import StrategyRegistry, StrategyMetadata
from analysis_v2.strategies.base import BaseStrategy


def test_strategy_registry_register_and_get():
    registry = StrategyRegistry()
    registry.register(DummyStrategy(), name="momentum")
    loaded = registry.get("momentum")
    assert loaded is not None


def test_strategy_registry_get_unknown():
    registry = StrategyRegistry()
    with pytest.raises(KeyError):
        registry.get("nonexistent_strategy")


def test_strategy_registry_list():
    registry = StrategyRegistry()
    registry.register(DummyStrategy(), name="test")
    entries = registry.list()
    names = [m.name for m in entries]
    assert "test" in names


def test_strategy_metadata():
    meta = StrategyMetadata(
        name="test_strategy",
        version="1.0",
        strategy_class="analysis_v2.strategies.templates.MomentumStrategy",
    )
    assert meta.name == "test_strategy"


class DummyStrategy(BaseStrategy):
    def generate_signals(self, factor, **kwargs):
        return factor > 0
    def get_weights(self, signals, **kwargs):
        return signals / signals.sum() if signals.sum() > 0 else signals
