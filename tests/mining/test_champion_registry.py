"""Tests for champion registry."""
import tempfile
from pathlib import Path

from analysis_v2.mining.champion_registry import (
    ChampionFactor, ChampionRegistrySnapshot, ChampionRegistry,
)


def test_champion_factor():
    cf = ChampionFactor(name="test", expression="close + volume")
    assert cf.expression == "close + volume"
    assert cf.name == "test"


def test_champion_registry_snapshot():
    snap = ChampionRegistrySnapshot()
    assert len(snap.champions) == 0


def test_champion_registry_register_and_get():
    with tempfile.TemporaryDirectory() as tmp:
        registry = ChampionRegistry(storage_path=tmp)
        champion = registry.register(
            name="test_stock", expression="close * 2",
            metrics={"ic_mean": 0.05},
        )
        assert champion.expression == "close * 2"
        loaded = registry.get("test_stock")
        assert loaded is not None
        assert loaded.expression == "close * 2"


def test_champion_registry_get_missing():
    with tempfile.TemporaryDirectory() as tmp:
        registry = ChampionRegistry(storage_path=tmp)
        result = registry.get("nonexistent")
        assert result is None


def test_champion_registry_demote():
    with tempfile.TemporaryDirectory() as tmp:
        registry = ChampionRegistry(storage_path=tmp)
        registry.register(name="test", expression="close", metrics={})
        assert registry.demote("test", status="archived")
        assert registry.get("test").status == "archived"


def test_champion_registry_promote():
    with tempfile.TemporaryDirectory() as tmp:
        registry = ChampionRegistry(storage_path=tmp)
        registry.register(name="test", expression="close", metrics={})
        registry.demote("test")
        assert registry.promote("test")
        assert registry.get("test").status == "active"


def test_champion_registry_list():
    with tempfile.TemporaryDirectory() as tmp:
        registry = ChampionRegistry(storage_path=tmp)
        registry.register(name="a", expression="close", metrics={})
        registry.register(name="b", expression="volume", metrics={})
        all_ = registry.list_all()
        assert len(all_) == 2


def test_champion_registry_update_metrics():
    with tempfile.TemporaryDirectory() as tmp:
        registry = ChampionRegistry(storage_path=tmp)
        registry.register(name="test", expression="close", metrics={"IC": 0.1})
        assert registry.update_metrics("test", {"IC": 0.2})
        assert registry.get("test").metrics["IC"] == 0.2


def test_champion_registry_leaderboard():
    with tempfile.TemporaryDirectory() as tmp:
        registry = ChampionRegistry(storage_path=tmp)
        registry.register(name="a", expression="close", metrics={"IC_IR": 0.5})
        registry.register(name="b", expression="volume", metrics={"IC_IR": 0.8})
        lb = registry.get_leaderboard(sort_by="IC_IR")
        assert len(lb) == 2
        assert lb[0].name == "b"
