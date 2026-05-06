"""Tests for factor profiles."""
import tempfile
import pytest

from analysis_v2.strategies.profiles import FactorProfile, ProfileManager, profile_to_strategy


def test_factor_profile():
    profile = FactorProfile(
        name="test_profile",
        factors=[{"name": "momentum_20d", "weight": 0.6}],
    )
    assert profile.name == "test_profile"


def test_factor_profile_defaults():
    profile = FactorProfile(name="minimal")
    assert profile.factors == []


def test_profile_manager_register_and_get():
    with tempfile.TemporaryDirectory() as tmp:
        manager = ProfileManager(profiles_dir=tmp)
        manager.create_profile(name="test", factors=[{"name": "close", "weight": 1.0}])
        loaded = manager.get_profile("test")
        assert loaded.name == "test"


def test_profile_manager_get_unknown():
    with tempfile.TemporaryDirectory() as tmp:
        manager = ProfileManager(profiles_dir=tmp)
        with pytest.raises(FileNotFoundError):
            manager.get_profile("nonexistent")


def test_profile_manager_list():
    with tempfile.TemporaryDirectory() as tmp:
        manager = ProfileManager(profiles_dir=tmp)
        manager.create_profile(name="p1", factors=[{"name": "a", "weight": 1.0}])
        manager.create_profile(name="p2", factors=[{"name": "b", "weight": 1.0}])
        names = manager.list_profiles()
        assert "p1" in names
        assert "p2" in names


def test_profile_to_strategy():
    profile = FactorProfile(name="momentum", factors=[{"name": "roc_20", "weight": 1.0}])
    strategy = profile_to_strategy(profile)
    assert strategy is not None
