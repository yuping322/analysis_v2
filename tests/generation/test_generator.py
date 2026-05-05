"""Tests for factor generator module."""
import pytest

from analysis_v2.generation.generator import FactorGenerator


def test_binary_combination_generates_expressions():
    gen = FactorGenerator()
    exprs = gen.generate_binary_combinations(
        ["close", "volume", "high"],
        max_depth=2, max_combinations=20,
    )
    assert len(exprs) > 0
    assert len(exprs) <= 20
    all_valid = all(isinstance(e, str) and len(e) > 0 for e in exprs)
    assert all_valid


def test_statistical_transform_contains_close():
    gen = FactorGenerator()
    exprs = gen.generate_statistical_transforms(["close"])
    # Should have generated at least some expressions with "close"
    close_exprs = [e for e in exprs if "close" in e]
    assert len(close_exprs) >= 1


def test_statistical_transform_generates_rank():
    gen = FactorGenerator()
    exprs = gen.generate_statistical_transforms(["close"])
    rank_exprs = [e for e in exprs if "rank" in e.lower()]
    assert len(rank_exprs) >= 1


def test_statistical_transform_generates_diff():
    gen = FactorGenerator()
    exprs = gen.generate_statistical_transforms(["close"])
    diff_exprs = [e for e in exprs if ".diff()" in e]
    assert len(diff_exprs) >= 1


def test_max_combinations_limit():
    gen = FactorGenerator()
    exprs = gen.generate_binary_combinations(
        ["close", "volume", "high", "low", "open"],
        max_depth=1, max_combinations=5,
    )
    assert len(exprs) <= 5


def test_generate_all_returns_expressions():
    gen = FactorGenerator()
    exprs = gen.generate_all(
        base_factors=["close", "volume"],
        max_combinations=30,
    )
    assert len(exprs) > 0
    assert all(isinstance(e, str) for e in exprs)


def test_empty_base_factors():
    gen = FactorGenerator()
    exprs = gen.generate_binary_combinations([], max_combinations=10)
    assert len(exprs) == 0
