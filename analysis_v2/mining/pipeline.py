"""Mining pipeline — integrate GA mining with evaluation pipeline."""
from __future__ import annotations

import pandas as pd

from analysis_v2.mining.genetic import GeneticMiner
from analysis_v2.types_integration import MiningResult


def mine_and_evaluate(
    base_factors: list[str],
    data: pd.DataFrame,
    return_column: str = "returns",
    population_size: int = 50,
    n_generations: int = 20,
) -> MiningResult:
    """Run genetic mining and return discovered factors.

    Args:
        base_factors: List of base factor expression strings
        data: DataFrame with factor columns and return_column
        return_column: Column name for forward returns
        population_size: GA population size
        n_generations: Number of generations to evolve

    Returns:
        MiningResult with best discovered factors
    """
    miner = GeneticMiner(
        base_factors=base_factors,
        data=data,
        return_column=return_column,
        population_size=population_size,
        n_generations=n_generations,
    )
    return miner.run()


def mine_with_fdr(
    miner: GeneticMiner,
    evaluation_module=None,
    fdr_alpha: float = 0.05,
) -> list[dict]:
    """Run mining and apply FDR correction to results.

    Args:
        miner: Configured GeneticMiner instance
        evaluation_module: analysis_v2.evaluation module (optional)
        fdr_alpha: FDR significance threshold

    Returns:
        Filtered list of best factors
    """
    result = miner.run()
    factors = result.best_factors

    if evaluation_module is not None and hasattr(evaluation_module, "FDRController"):
        fdr = evaluation_module.FDRController(alpha=fdr_alpha)
        fdr_result = fdr.correct(
            pvalues=[1.0 - f["fitness"] for f in factors if "fitness" in f]
        )
        if fdr_result is not None:
            n_rejected = getattr(fdr_result, "num_rejected", 0)
            factors = factors[:max(n_rejected, 1)]

    return factors
