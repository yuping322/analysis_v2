"""Mining pipeline — integrate GA mining with evaluation pipeline."""

from __future__ import annotations

from typing import Any

import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic
from analysis_v2.core.types import MiningResult
from analysis_v2.mining.genetic import GeneticMiner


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
    max_ic_correlation: float = 0.7,
) -> list[dict]:
    """Run mining and apply FDR correction + IC correlation dedup to results.

    Args:
        miner: Configured GeneticMiner instance
        evaluation_module: analysis_v2.evaluation module (optional)
        fdr_alpha: FDR significance threshold
        max_ic_correlation: Maximum allowed IC series correlation between
            selected factors. Factors with IC correlation above this
            threshold are deduplicated (only the higher-fitness one kept).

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
            factors = factors[: max(n_rejected, 1)]

    if max_ic_correlation < 1.0 and len(factors) > 1:
        factors = _dedup_by_ic_correlation(
            miner=miner,
            factors=factors,
            max_corr=max_ic_correlation,
        )

    return factors


def _dedup_by_ic_correlation(
    miner: GeneticMiner,
    factors: list[dict],
    max_corr: float,
) -> list[dict]:
    """Greedy IC-correlation based dedup, keeping the highest-fitness factors."""
    sorted_factors = sorted(factors, key=lambda f: f.get("fitness", 0), reverse=True)
    selected: list[dict] = []
    selected_ic_series: list[pd.Series] = []

    for factor in sorted_factors:
        expr = factor.get("expression", "")
        if not expr:
            continue

        ic_series = _compute_ic_series(miner, expr)
        if ic_series is None or len(ic_series.dropna()) < 5:
            selected.append(factor)
            continue

        is_duplicate = False
        for existing_ic in selected_ic_series:
            common = ic_series.dropna().align(existing_ic.dropna(), join="inner")
            if len(common[0]) < 5:
                continue
            corr = common[0].corr(common[1])
            if not pd.isna(corr) and abs(corr) > max_corr:
                is_duplicate = True
                break

        if not is_duplicate:
            selected.append(factor)
            selected_ic_series.append(ic_series)

    return selected


def _compute_ic_series(miner: GeneticMiner, expression: str) -> pd.Series | None:
    """Compute IC time series for a given factor expression."""
    try:
        factor_values = miner._compute_expr(expression)  # noqa: SLF001
        if factor_values is None or factor_values.dropna().shape[0] < 10:
            return None
    except Exception:
        return None

    if miner._is_multi_stock():  # noqa: SLF001
        try:
            factor_panel = factor_values.unstack()
            returns_panel = miner.data[miner.return_column].unstack()
            return cross_sectional_ic(factor_panel, returns_panel)
        except Exception:
            return None

    return_values = miner.return_values
    if return_values is None:
        return None

    aligned = pd.DataFrame(
        {
            "factor": factor_values,
            "return": return_values,
        }
    ).dropna()

    if len(aligned) < 25:
        return None

    ic_series = []
    dates = []
    for i in range(20, len(aligned)):
        w = aligned.iloc[i - 20 : i]
        ic_val = w["factor"].corr(w["return"])
        if not pd.isna(ic_val):
            ic_series.append(ic_val)
            dates.append(aligned.index[i])

    if len(ic_series) < 5:
        return None
    return pd.Series(ic_series, index=pd.DatetimeIndex(dates))


def mine_with_walk_forward(
    base_factors: list[str],
    data: pd.DataFrame,
    config: dict[str, Any],
    return_column: str = "returns",
    population_size: int = 50,
    n_generations: int = 20,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> MiningResult:
    """Run GA mining with walk-forward validation.

    Splits data chronologically into train/val/test periods.
    Evolves factors on the training period, then validates discovered
    factors on the validation period. Factors that fail to maintain
    IC_IR within 50% of their training-period value are discarded.

    Args:
        base_factors: List of base factor expression strings
        data: DataFrame with factor columns and return_column
        config: Configuration dict forwarded to GeneticMiner
        return_column: Column name for forward returns
        population_size: GA population size
        n_generations: Number of generations to evolve
        train_ratio: Fraction of data used for training (first chunk)
        val_ratio: Fraction of data used for validation (middle chunk)

    Returns:
        MiningResult with walk-forward validated factors
    """
    if train_ratio + val_ratio >= 1.0:
        val_ratio = 1.0 - train_ratio - 0.05

    if isinstance(data.index, pd.MultiIndex):
        dates = data.index.get_level_values(0).unique().sort_values()
        n_dates = len(dates)
        train_end = max(1, int(n_dates * train_ratio))
        val_end = max(train_end + 1, int(n_dates * (train_ratio + val_ratio)))
        train_dates = dates[:train_end]
        val_dates = dates[train_end:val_end]
        test_dates = dates[val_end:] if val_end < n_dates else pd.Index([])

        train_data = data.loc[train_dates]
        val_data = data.loc[val_dates]
        test_data = data.loc[test_dates] if len(test_dates) > 0 else pd.DataFrame()
    else:
        n = len(data)
        train_end = max(1, int(n * train_ratio))
        val_end = max(train_end + 1, int(n * (train_ratio + val_ratio)))
        train_data = data.iloc[:train_end]
        val_data = data.iloc[train_end:val_end]
        test_data = data.iloc[val_end:] if val_end < n else pd.DataFrame()

    miner = GeneticMiner(
        base_factors=base_factors,
        data=train_data,
        return_column=return_column,
        population_size=population_size,
        n_generations=n_generations,
        **{
            k: v
            for k, v in config.items()
            if k
            in {
                "cx_prob",
                "mut_prob",
                "max_depth",
                "early_stop_patience",
                "eval_sample_ratio",
            }
        },
    )
    train_result = miner.run()

    if not train_result.best_factors:
        return MiningResult(
            best_factors=[],
            fitness_history=train_result.fitness_history,
            generation_stats=train_result.generation_stats,
            elapsed_seconds=train_result.elapsed_seconds,
            diversity_history=train_result.diversity_history,
            early_stopped=train_result.early_stopped,
            stagnation_count=train_result.stagnation_count,
        )

    val_miner = GeneticMiner(
        base_factors=base_factors,
        data=val_data,
        return_column=return_column,
        population_size=2,
        n_generations=1,
    )

    validated_factors = []
    for factor_entry in train_result.best_factors:
        expr = factor_entry.get("expression", "")
        train_ic_ir = abs(factor_entry.get("ic_ir", 0))

        val_individual = val_miner._random_individual()  # noqa: SLF001
        val_individual[0] = expr
        val_fitness = val_miner._evaluate_fitness(val_individual)  # noqa: SLF001
        val_ic_ir = abs(getattr(val_individual, "ic_ir", 0))

        if train_ic_ir > 1e-6:
            ratio = val_ic_ir / train_ic_ir
        else:
            ratio = 1.0 if val_ic_ir < 1e-6 else 0.0

        if ratio >= 0.5:
            factor_entry["val_ic_ir"] = val_ic_ir
            factor_entry["train_ic_ir"] = train_ic_ir
            factor_entry["val_ratio"] = ratio
            validated_factors.append(factor_entry)

    has_test = not test_data.empty
    if has_test and validated_factors:
        test_miner = GeneticMiner(
            base_factors=base_factors,
            data=test_data,
            return_column=return_column,
            population_size=2,
            n_generations=1,
        )
        for entry in validated_factors:
            expr = entry.get("expression", "")
            test_ind = test_miner._random_individual()  # noqa: SLF001
            test_ind[0] = expr
            test_miner._evaluate_fitness(test_ind)  # noqa: SLF001
            entry["test_ic_ir"] = abs(getattr(test_ind, "ic_ir", 0))
            entry["test_ic_mean"] = float(getattr(test_ind, "ic_mean", 0))

    return MiningResult(
        best_factors=validated_factors,
        fitness_history=train_result.fitness_history,
        generation_stats={
            **train_result.generation_stats,
            "walk_forward": True,
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "n_train": len(train_data),
            "n_val": len(val_data),
            "n_test": len(test_data),
            "n_validated": len(validated_factors),
            "n_total_candidates": len(train_result.best_factors),
        },
        pareto_front=train_result.pareto_front,
        elapsed_seconds=train_result.elapsed_seconds,
        diversity_history=train_result.diversity_history,
        early_stopped=train_result.early_stopped,
        stagnation_count=train_result.stagnation_count,
    )
