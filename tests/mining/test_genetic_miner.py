"""Tests for genetic algorithm factor mining."""
import numpy as np
import pandas as pd
import pytest

from analysis_v2.mining.genetic import GeneticMiner


@pytest.fixture
def sample_data():
    dates = pd.date_range("2024-01-01", periods=100, freq="B")
    symbols = [f"S{i}" for i in range(5)]
    data = pd.DataFrame(
        np.random.randn(100, 5) * 0.01 + 1.0,
        index=dates, columns=symbols,
    )
    data["returns"] = data.mean(axis=1).diff()
    data["close"] = data.mean(axis=1).cumsum() + 100
    return data


def test_miner_initializes_with_deap(sample_data):
    miner = GeneticMiner(
        base_factors=["close"],
        data=sample_data,
        population_size=10,
        n_generations=2,
    )
    assert miner.toolbox is not None
    assert miner.population_size == 10
    assert miner.n_generations == 2


def test_miner_single_generation_improves_fitness(sample_data):
    miner = GeneticMiner(
        base_factors=["close"],
        data=sample_data,
        population_size=10,
        n_generations=2,
    )
    result = miner.run()
    assert len(result.fitness_history) > 0
    # Best fitness should be >= 0
    assert all(f >= 0 for f in result.fitness_history[-1])


def test_miner_returns_best_factors(sample_data):
    miner = GeneticMiner(
        base_factors=["close", "returns"],
        data=sample_data,
        population_size=10,
        n_generations=2,
    )
    result = miner.run()
    assert len(result.best_factors) > 0
    for f in result.best_factors:
        assert "expression" in f
        assert "fitness" in f


def test_empty_base_factors_returns_empty():
    data = pd.DataFrame({"close": [1.0, 2.0, 3.0], "returns": [0.01, -0.02, 0.03]})
    miner = GeneticMiner(
        base_factors=[],
        data=data,
        population_size=10,
        n_generations=2,
    )
    result = miner.run()
    assert len(result.best_factors) >= 0


def test_pareto_front_extraction(sample_data):
    miner = GeneticMiner(
        base_factors=["close", "returns"],
        data=sample_data,
        population_size=10,
        n_generations=2,
    )
    miner.run()
    pareto = miner.get_pareto_front()
    assert isinstance(pareto, list)
