"""Strategy parameter search (3-layer: enumeration, random, forward selection)."""

from __future__ import annotations

import itertools
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from analysis_v2.strategies.base import BaseStrategy


@dataclass
class SearchConfig:
    method: str = "random"
    n_trials: int = 100
    cross_validation_folds: int = 3
    scoring_metric: str = "sharpe_ratio"
    max_drawdown_limit: float = -0.3
    random_seed: int = 42


@dataclass
class SearchResult:
    best_params: dict
    best_score: float
    all_trials: list[dict] = field(default_factory=list)
    search_time_seconds: float = 0.0


def _sample_from_distribution(param: str, dist: Any, rng: random.Random) -> Any:
    if isinstance(dist, dict):
        kind = dist.get("type", "")
        if kind == "uniform":
            low = dist["low"]
            high = dist["high"]
            return rng.uniform(low, high)
        if kind == "loguniform":
            low = math.log(dist["low"])
            high = math.log(dist["high"])
            return math.exp(rng.uniform(low, high))
        if kind == "choice":
            return rng.choice(dist["values"])
    elif isinstance(dist, (list, tuple)):
        return rng.choice(dist)
    return dist


def enumerate_templates(
    template_names: list[str], param_grids: dict[str, list]
) -> list[dict]:
    keys = list(param_grids.keys())
    values = list(param_grids.values())
    combinations = list(itertools.product(*values))
    configs: list[dict] = []
    for combo in combinations:
        config: dict = dict(zip(keys, combo, strict=False))
        config["template_names"] = template_names
        configs.append(config)
    return configs


def random_search(
    strategy_class: type[BaseStrategy],
    param_distributions: dict,
    data: pd.DataFrame,
    config: SearchConfig,
    backtest_fn: Callable,
) -> SearchResult:
    rng = random.Random(config.random_seed)
    param_names = list(param_distributions.keys())

    best_params: dict = {}
    best_score: float = -float("inf")
    all_trials: list[dict] = []
    start = time.time()

    for trial_idx in range(config.n_trials):
        params = {
            name: _sample_from_distribution(name, param_distributions[name], rng)
            for name in param_names
        }
        instance = strategy_class(
            **{k: v for k, v in params.items() if k in [p for p in param_names]}
        )
        try:
            result = backtest_fn(instance, data, config)
            score = getattr(result, config.scoring_metric, 0.0)
            max_dd = getattr(result, "max_drawdown", 0.0)
            reject = max_dd < config.max_drawdown_limit
            trial_record = {
                "trial": trial_idx,
                "params": params,
                "score": score,
                "max_drawdown": max_dd,
                "rejected": reject,
            }
            all_trials.append(trial_record)
            if not reject and score > best_score:
                best_score = score
                best_params = params
        except Exception:
            all_trials.append(
                {
                    "trial": trial_idx,
                    "params": params,
                    "score": -float("inf"),
                    "rejected": True,
                }
            )

    elapsed = time.time() - start

    best_params = best_params or (all_trials[0]["params"] if all_trials else {})
    return SearchResult(
        best_params=best_params,
        best_score=best_score,
        all_trials=all_trials,
        search_time_seconds=elapsed,
    )


def forward_selection(
    strategy_class: type[BaseStrategy],
    param_grid: dict[str, list],
    data: pd.DataFrame,
    config: SearchConfig,
    backtest_fn: Callable,
) -> SearchResult:
    param_names = list(param_grid.keys())
    current_params: dict[str, Any] = {}
    all_trials: list[dict] = []
    best_score_global: float = -float("inf")
    best_params_global: dict = {}
    start = time.time()

    for param_name in param_names:
        candidates = param_grid[param_name]
        default_val = candidates[0]
        current_params.setdefault(param_name, default_val)

        best_val = current_params[param_name]
        best_score_param = -float("inf")

        for val in candidates:
            trial_params = dict(current_params)
            trial_params[param_name] = val
            instance = strategy_class(**trial_params)
            try:
                result = backtest_fn(instance, data, config)
                score = getattr(result, config.scoring_metric, 0.0)
                max_dd = getattr(result, "max_drawdown", 0.0)
                reject = max_dd < config.max_drawdown_limit
                all_trials.append(
                    {
                        "params": trial_params,
                        "score": score,
                        "max_drawdown": max_dd,
                        "rejected": reject,
                    }
                )
                if not reject and score > best_score_param:
                    best_score_param = score
                    best_val = val
                if not reject and score > best_score_global:
                    best_score_global = score
                    best_params_global = dict(trial_params)
            except Exception:
                all_trials.append(
                    {
                        "params": trial_params,
                        "score": -float("inf"),
                        "rejected": True,
                    }
                )

        current_params[param_name] = best_val

    elapsed = time.time() - start
    best_params_global = best_params_global or current_params
    return SearchResult(
        best_params=best_params_global,
        best_score=best_score_global,
        all_trials=all_trials,
        search_time_seconds=elapsed,
    )
