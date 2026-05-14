"""Robust Genetic Miner — multi-period validation, single-factor transform bias.

Core changes vs GeneticMiner:
  1. Evaluates each candidate on MULTIPLE time periods
  2. Fitness = avg(|IC_IR|) × consistency_bonus  (bonus if positive in all periods)
  3. 70% bias toward single-factor transforms: abs(x), log(x), zscore(x), sqrt(x), rank(x)
  4. Penalizes expressions referencing 3+ different factor columns
"""

from __future__ import annotations

import logging
import random
import re

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic
from analysis_v2.core.types import MiningResult

try:
    from deap import base, creator, tools

    DEAP_AVAILABLE = True
except ImportError:
    DEAP_AVAILABLE = False

logger = logging.getLogger(__name__)

UNARY_OPS = ["log", "sqrt", "abs", "rank", "zscore"]
ROLLING_OPS = ["sma", "ema", "std"]
BINARY_OPS = ["+", "-", "*", "/"]
WINDOW_OPTIONS = [5, 10, 20, 60]
MAX_NODES_PENALTY = 50


def _safe_log(x):
    return np.log(x.abs().clip(lower=1e-12))


def _safe_sqrt(x):
    return np.sqrt(x.clip(lower=0))


def _safe_rank(x):
    return x.rank(pct=True)


def _safe_zscore(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def _safe_sma(x, w):
    return x.rolling(w, min_periods=w // 2).mean()


def _safe_ema(x, w):
    return x.ewm(span=w, min_periods=w // 2).mean()


def _safe_std(x, w):
    return x.rolling(w, min_periods=w // 2).std()


def count_nodes(expr: str) -> int:
    return len(re.findall(r"[a-zA-Z_]\w*|[-+*/()]|\d+\.?\d*", expr))


def expr_depth(expr: str) -> int:
    d = m = 0
    for ch in expr:
        if ch == "(":
            d += 1
            m = max(m, d)
        elif ch == ")":
            d -= 1
    return m


def count_factor_refs(expr: str, factor_names: set[str]) -> int:
    """Count how many distinct base factor columns appear in the expression."""
    found = set()
    for name in factor_names:
        if re.search(r"\b" + re.escape(name) + r"\b", expr):
            found.add(name)
    return len(found)


class RobustGeneticMiner:
    """DEAP-based GA with multi-period validation and single-factor transform bias.

    Args:
        period_data: dict of {period_name: DataFrame} — each has MultiIndex (date,symbol)
                     and same set of factor columns + 'returns'.
        base_factors: list of factor column names.
        return_column: 'returns'.
        transform_bias: fraction (0-1) of initial population that are single-factor transforms.
        population_size: GA population.
        n_generations: max generations.
    """

    def __init__(
        self,
        period_data: dict[str, pd.DataFrame],
        base_factors: list[str],
        return_column: str = "returns",
        transform_bias: float = 0.7,
        population_size: int = 60,
        n_generations: int = 20,
        cx_prob: float = 0.7,
        mut_prob: float = 0.3,
        max_depth: int = 5,
        early_stop_patience: int = 6,
        eval_sample_ratio: float = 1.0,
    ):
        if not DEAP_AVAILABLE:
            raise ImportError("DEAP not installed: pip install analysis_v2[mining]")

        self.periods = period_data
        self.period_names = list(period_data.keys())
        self.base_factors = base_factors
        self.factor_set = set(base_factors)
        self.return_column = return_column
        self.transform_bias = transform_bias
        self.population_size = population_size
        self.n_generations = n_generations
        self.cx_prob = cx_prob
        self.mut_prob = mut_prob
        self.max_depth = max_depth
        self.early_stop_patience = early_stop_patience
        self.eval_sample_ratio = eval_sample_ratio

        self.return_values = {
            name: df[return_column] if return_column in df.columns else None
            for name, df in period_data.items()
        }

        self._setup_deap()
        self._population = None
        self._halloffame = None
        self._logbook = None

    def _setup_deap(self):
        if not hasattr(creator, "FitnessMax"):
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", list, fitness=creator.FitnessMax)

        self.toolbox = base.Toolbox()
        self.toolbox.register("individual", self._random_individual)
        self.toolbox.register(
            "population", tools.initRepeat, list, self.toolbox.individual
        )
        self.toolbox.register("mate", self._crossover)
        self.toolbox.register("mutate", self._mutate, indpb=0.2)
        self.toolbox.register("select", tools.selTournament, tournsize=3)
        self.toolbox.register("evaluate", self._evaluate_fitness)

        self.stats = tools.Statistics(lambda ind: ind.fitness.values)
        self.stats.register("avg", np.mean)
        self.stats.register("min", np.min)
        self.stats.register("max", np.max)

    def _random_individual(self):
        """Generate individual: 70% single-factor transforms, 30% multi-factor."""
        if not self.base_factors:
            return creator.Individual(["close"])

        vars_ = self.base_factors

        if random.random() < self.transform_bias:
            # Single-factor transform
            var = random.choice(vars_)
            op = random.choice(UNARY_OPS)
            return creator.Individual([f"{op}({var})"])
        # Rolling or binary
        t = random.choice(["rolling", "binary", "unary", "single"])
        if t == "rolling":
            var = random.choice(vars_)
            op = random.choice(ROLLING_OPS)
            w = random.choice(WINDOW_OPTIONS)
            return creator.Individual([f"{op}({var}, {w})"])
        if t == "unary":
            var = random.choice(vars_)
            op = random.choice(UNARY_OPS)
            return creator.Individual([f"{op}({var})"])
        if t == "single":
            return creator.Individual([random.choice(vars_)])
        v1, v2 = random.sample(vars_, 2) if len(vars_) >= 2 else (vars_[0], vars_[0])
        op = random.choice(BINARY_OPS)
        return creator.Individual([f"({v1} {op} {v2})"])

    def _compute_expr(self, expr: str, data: pd.DataFrame) -> pd.Series | None:
        safe = {"np": np, "pd": pd}
        for c in data.columns:
            safe[c] = data[c]
        safe.update(
            log=_safe_log,
            sqrt=_safe_sqrt,
            abs=np.abs,
            rank=_safe_rank,
            zscore=_safe_zscore,
            sma=_safe_sma,
            ema=_safe_ema,
            std=_safe_std,
        )
        try:
            r = eval(expr, {"__builtins__": {}}, safe)
            if isinstance(r, pd.Series):
                return r.replace([np.inf, -np.inf], np.nan)
            if isinstance(r, (int, float, np.number)):
                return pd.Series(float(r), index=data.index)
            return None
        except Exception:
            return None

    def _eval_on_period(
        self, expr: str, data: pd.DataFrame, returns: pd.Series | None
    ) -> tuple:
        """Evaluate on one period. Returns (ic_mean, ic_ir, ic_pos_ratio) or (None,None,None)."""
        fv = self._compute_expr(expr, data)
        if fv is None or fv.dropna().shape[0] < 20:
            return None, None, None
        if returns is None:
            return None, None, None

        n_factors = count_factor_refs(expr, self.factor_set)
        complexity_penalty = min(1.0, count_nodes(expr) / MAX_NODES_PENALTY)
        depth_penalty = max(0, expr_depth(expr) - self.max_depth) * 0.15
        multi_factor_penalty = max(0, n_factors - 2) * 0.05

        try:
            f_panel = fv.unstack()
            r_panel = returns.unstack()
            ic_series = cross_sectional_ic(f_panel, r_panel)
        except Exception:
            return None, None, None

        valid = ic_series.dropna()
        if len(valid) < 10:
            return None, None, None

        ic_m = float(valid.mean())
        ic_ir = float(valid.mean() / (valid.std() + 1e-8))
        ic_pr = float((valid > 0).mean())
        return ic_m, ic_ir, ic_pr

    def _evaluate_fitness(self, individual):
        """Multi-period fitness: average |IC_IR| × consistency_bonus - penalties."""
        expr = individual[0]
        n_factors = count_factor_refs(expr, self.factor_set)
        depth = expr_depth(expr)
        n_nodes = count_nodes(expr)

        period_results = []
        ic_irs = []
        for name in self.period_names:
            data = self.periods[name]
            rv = self.return_values[name]
            ic_m, ic_ir, ic_pr = self._eval_on_period(expr, data, rv)
            period_results.append((ic_m, ic_ir, ic_pr))
            if ic_ir is not None:
                ic_irs.append(ic_ir)

        valid_periods = [r for r in period_results if r[0] is not None]
        if not valid_periods:
            individual.ic_mean = 0.0
            individual.ic_ir = 0.0
            individual.ic_positive_ratio = 0.0
            individual.complexity = n_nodes
            individual.depth = depth
            individual.n_periods_valid = 0
            individual.all_positive = False
            individual.multi_factor_penalty = 0
            return (0.0,)

        # Core metrics: avg of |IC_IR| across periods
        avg_abs_ic_ir = float(np.mean([abs(p[1]) for p in valid_periods]))
        avg_ic = float(np.mean([abs(p[0]) for p in valid_periods]))
        avg_ic_pr = float(np.mean([p[2] for p in valid_periods]))

        # Consistency bonus: factor works in ALL periods (IC_IR > 0 or better yet IC_IR > 0.1)
        all_positive = all(p[1] is not None and abs(p[1]) > 0.1 for p in valid_periods)
        consistency_bonus = 0.3 if all_positive else 0.0

        # All periods must at least have data (if some are NaN, penalty)
        period_coverage = len(valid_periods) / len(self.period_names)
        coverage_bonus = period_coverage * 0.1

        # Penalties
        complexity_penalty = min(1.0, n_nodes / MAX_NODES_PENALTY) * 0.15
        depth_penalty = max(0, depth - self.max_depth) * 0.1
        multi_factor_penalty = max(0, n_factors - 2) * 0.08  # penalize 3+ factors

        composite = (
            avg_abs_ic_ir * 0.40
            + avg_ic * 0.20
            + avg_ic_pr * 0.10
            + consistency_bonus
            + coverage_bonus
            - complexity_penalty
            - depth_penalty
            - multi_factor_penalty
        )

        individual.ic_mean = avg_ic
        individual.ic_ir = avg_abs_ic_ir
        individual.ic_positive_ratio = avg_ic_pr
        individual.complexity = n_nodes
        individual.depth = depth
        individual.n_periods_valid = len(valid_periods)
        individual.all_positive = all_positive
        individual.multi_factor_penalty = multi_factor_penalty
        individual.period_ic_irs = [
            round(p[1], 4) if p[1] is not None else 0 for p in period_results
        ]

        return (max(composite, -1e-6),)

    def _crossover(self, ind1, ind2):
        expr1, expr2 = ind1[0], ind2[0]
        if random.random() < 0.7:
            ops1 = [i for i, ch in enumerate(expr1) if ch in "+-*/"]
            ops2 = [i for i, ch in enumerate(expr2) if ch in "+-*/"]
            if ops1 and ops2:
                p1 = random.choice(ops1)
                p2 = random.choice(ops2)
                child1 = expr1[:p1] + expr2[p2:]
                child2 = expr2[:p2] + expr1[p1:]
                if child1 and child2:
                    return creator.Individual([child1]), creator.Individual([child2])
        return creator.Individual([expr1]), creator.Individual([expr2])

    def _mutate(self, individual, indpb=0.2):
        """Mutate: change ops, swap variables, or regenerate."""
        expr = individual[0]
        var_names = self.base_factors

        # Change a unary op
        for uop in UNARY_OPS:
            if uop in expr and random.random() < indpb:
                others = [o for o in UNARY_OPS if o != uop]
                if others:
                    expr = expr.replace(uop, random.choice(others), 1)
                break

        # Change variable (factor name)
        if random.random() < 0.3 and var_names:
            for var in var_names:
                if var in expr and random.random() < indpb:
                    others = [v for v in var_names if v != var]
                    if others:
                        expr = expr.replace(var, random.choice(others), 1)
                    break

        # 30% chance to replace entirely with a new random expression
        if random.random() < 0.3:
            new_ind = creator.Individual([self._random_individual()[0]])
            return (new_ind,)

        return (creator.Individual([expr]),)

    def run(self) -> MiningResult:
        if not self.base_factors:
            return MiningResult(best_factors=[], fitness_history=[])

        pop = self.toolbox.population(n=self.population_size)
        fitnesses = list(map(self.toolbox.evaluate, pop))
        for ind, fit in zip(pop, fitnesses):
            ind.fitness.values = fit

        hof = tools.HallOfFame(20)
        hof.update(pop)

        logbook = tools.Logbook()
        logbook.record(gen=0, **self.stats.compile(pop))

        best_fit = max(ind.fitness.values[0] for ind in pop)
        stagnation = 0
        early = False
        diversity_history = []
        best_per_gen = []

        for gen in range(1, self.n_generations + 1):
            unique = len(set(ind[0] for ind in pop))
            diversity = unique / len(pop)
            diversity_history.append(diversity)

            gen_best = max(range(len(pop)), key=lambda i: pop[i].fitness.values[0])
            gen_fit = float(pop[gen_best].fitness.values[0])
            best_per_gen.append(
                {
                    "generation": gen,
                    "expression": pop[gen_best][0],
                    "fitness": gen_fit,
                    "diversity": diversity,
                    "n_unique": unique,
                }
            )

            if gen_fit > best_fit + 1e-8:
                best_fit = gen_fit
                stagnation = 0
            else:
                stagnation += 1

            if stagnation >= self.early_stop_patience:
                early = True
                logbook.record(gen=gen, **self.stats.compile(pop))
                break

            offspring = self.toolbox.select(pop, len(pop))
            offspring = list(map(self.toolbox.clone, offspring))

            for i in range(1, len(offspring), 2):
                if random.random() < self.cx_prob:
                    o1, o2 = self.toolbox.mate(offspring[i - 1], offspring[i])
                    offspring[i - 1], offspring[i] = o1, o2
                    del offspring[i - 1].fitness.values
                    del offspring[i].fitness.values

            for i in range(len(offspring)):
                if random.random() < self.mut_prob:
                    (offspring[i],) = self.toolbox.mutate(offspring[i])
                    del offspring[i].fitness.values

            invalid = [ind for ind in offspring if not ind.fitness.valid]
            for ind, fit in zip(invalid, map(self.toolbox.evaluate, invalid)):
                ind.fitness.values = fit

            if diversity < 0.2:
                n_inject = max(1, int(self.population_size * 0.1))
                idxs = random.sample(
                    range(len(offspring)), min(n_inject, len(offspring))
                )
                for idx in idxs:
                    new_ind = self.toolbox.individual()
                    new_ind.fitness.values = self.toolbox.evaluate(new_ind)
                    offspring[idx] = new_ind

            pop[:] = offspring
            hof.update(pop)
            logbook.record(gen=gen, **self.stats.compile(pop))

        self._population = pop
        self._halloffame = hof
        self._logbook = logbook

        best_factors = []
        for i, ind in enumerate(hof):
            extra = {}
            for attr in [
                "ic_mean",
                "ic_ir",
                "ic_positive_ratio",
                "complexity",
                "depth",
                "n_periods_valid",
                "all_positive",
                "multi_factor_penalty",
                "period_ic_irs",
            ]:
                if hasattr(ind, attr):
                    extra[attr] = getattr(ind, attr)
            best_factors.append(
                {
                    "rank": i + 1,
                    "expression": ind[0],
                    "fitness": float(ind.fitness.values[0]),
                    **extra,
                }
            )

        # Sort: first by all_positive, then by n_periods_valid, then by fitness
        best_factors.sort(
            key=lambda f: (
                f.get("all_positive", False),
                f.get("n_periods_valid", 0),
                f["fitness"],
            ),
            reverse=True,
        )

        return MiningResult(
            best_factors=best_factors,
            fitness_history=[list(r) for r in logbook],
            generation_stats={
                "n_generations": gen,
                "population_size": self.population_size,
                "n_base_factors": len(self.base_factors),
                "n_periods": len(self.period_names),
                "max_depth": self.max_depth,
                "transform_bias": self.transform_bias,
            },
            pareto_front=list(hof),
            diversity_history=diversity_history,
            early_stopped=early,
            stagnation_count=stagnation,
        )
