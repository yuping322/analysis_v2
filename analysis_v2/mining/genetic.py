"""Genetic algorithm factor mining engine — DEAP-based factor discovery."""
from __future__ import annotations

import random
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.types_integration import MiningResult

try:
    from deap import base, creator, tools
    DEAP_AVAILABLE = True
except ImportError:
    DEAP_AVAILABLE = False


class GeneticMiner:
    """DEAP-based genetic algorithm for automatic factor discovery.

    Uses genetic programming to evolve factor expressions, evaluating
    fitness based on Information Coefficient (IC) with forward returns.
    """

    def __init__(
        self,
        base_factors: list[str],
        data: pd.DataFrame,
        return_column: str = "returns",
        population_size: int = 50,
        n_generations: int = 20,
        cx_prob: float = 0.7,
        mut_prob: float = 0.3,
    ):
        if not DEAP_AVAILABLE:
            raise ImportError("DEAP not installed. Run: pip install analysis_v2[mining]")

        self.base_factors = base_factors
        self.data = data
        self.return_column = return_column
        self.population_size = population_size
        self.n_generations = n_generations
        self.cx_prob = cx_prob
        self.mut_prob = mut_prob
        self.return_values = data[return_column] if return_column in data.columns else None

        self._setup_deap()
        self._population = None
        self._halloffame = None
        self._logbook = None

    def _setup_deap(self):
        """Setup DEAP toolbox with genetic operators."""
        if not hasattr(creator, "FitnessMax"):
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", list, fitness=creator.FitnessMax)

        self.toolbox = base.Toolbox()
        self.toolbox.register("individual", self._random_individual)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        self.toolbox.register("mate", self._crossover)
        self.toolbox.register("mutate", self._mutate, indpb=0.2)
        self.toolbox.register("select", tools.selTournament, tournsize=3)
        self.toolbox.register("evaluate", self._evaluate_fitness)

        self.stats = tools.Statistics(lambda ind: ind.fitness.values)
        self.stats.register("avg", np.mean)
        self.stats.register("min", np.min)
        self.stats.register("max", np.max)

    def _random_individual(self):
        """Generate a random factor expression individual."""
        if not self.base_factors:
            return creator.Individual(["close"])

        var_names = self.base_factors.copy()
        expr_type = random.choice(["single", "binary"])

        if expr_type == "single" or len(var_names) == 1:
            var = random.choice(var_names)
            ind = creator.Individual([var])
            return ind

        var1, var2 = random.sample(var_names, 2)
        op = random.choice(["+", "-", "*", "/"])
        ind = creator.Individual([f"({var1} {op} {var2})"])
        return ind

    def _evaluate_fitness(self, individual):
        """Evaluate factor fitness using IC correlation with returns."""
        expr = individual[0]
        try:
            factor_values = self._compute_expr(expr)
            if factor_values is None or factor_values.dropna().shape[0] < 10:
                return (0.0,)

            if self.return_values is not None:
                aligned = pd.DataFrame({
                    "factor": factor_values,
                    "return": self.return_values,
                }).dropna()
                if len(aligned) < 10:
                    return (0.0,)
                ic = aligned["factor"].corr(aligned["return"])
                if pd.isna(ic):
                    return (0.0,)
                return (abs(float(ic)),)

            return (float(factor_values.std() / (factor_values.mean() + 1e-8)),)
        except Exception:
            return (0.0,)

    def _compute_expr(self, expr: str):
        """Compute a factor expression against the data."""
        safe_dict = {"np": np, "pd": pd}
        for col in self.data.columns:
            safe_dict[col] = self.data[col]

        if not safe_dict:
            return None

        try:
            result = eval(expr, {"__builtins__": {}}, safe_dict)
            if isinstance(result, pd.Series):
                result = result.replace([np.inf, -np.inf], np.nan)
                return result
            if isinstance(result, (int, float, np.number)):
                return pd.Series(float(result), index=self.data.index)
            return None
        except Exception:
            return None

    def _crossover(self, ind1, ind2):
        """Crossover two individuals by swapping sub-expressions."""
        expr1, expr2 = ind1[0], ind2[0]
        vars1 = [v for v in self.base_factors if v in expr1]
        vars2 = [v for v in self.base_factors if v in expr2]

        if vars1 and vars2 and random.random() < 0.7:
            v1 = random.choice(vars1)
            v2 = random.choice(vars2)
            child1 = creator.Individual([expr1.replace(v1, v2, 1)])
            child2 = creator.Individual([expr2.replace(v2, v1, 1)])
            return (child1, child2)

        return (creator.Individual([expr2]), creator.Individual([expr1]))

    def _mutate(self, individual, indpb=0.2):
        """Mutate an individual by changing operators or variables."""
        expr = individual[0]
        var_names = self.base_factors.copy()

        if random.random() < 0.3:
            for op in ["+", "-", "*", "/"]:
                if op in expr and random.random() < indpb:
                    new_op = random.choice([o for o in ["+", "-", "*", "/"] if o != op])
                    expr = expr.replace(op, new_op, 1)
                    break

        if random.random() < 0.3 and var_names:
            for var in var_names:
                if var in expr and random.random() < indpb:
                    others = [v for v in var_names if v != var]
                    if others:
                        expr = expr.replace(var, random.choice(others), 1)
                    break

        mutated = creator.Individual([expr])
        return (mutated,)

    def run(self) -> MiningResult:
        """Execute the genetic algorithm evolution."""
        if not self.base_factors:
            return MiningResult(best_factors=[], fitness_history=[])

        population = self.toolbox.population(n=self.population_size)
        fitnesses = list(map(self.toolbox.evaluate, population))
        for ind, fit in zip(population, fitnesses):
            ind.fitness.values = fit

        halloffame = tools.HallOfFame(10)
        halloffame.update(population)

        logbook = tools.Logbook()
        logbook.record(gen=0, **self.stats.compile(population))

        for gen in range(1, self.n_generations + 1):
            offspring = self.toolbox.select(population, len(population))
            offspring = list(map(self.toolbox.clone, offspring))

            for i in range(1, len(offspring), 2):
                if random.random() < self.cx_prob:
                    offspring[i - 1], offspring[i] = self.toolbox.mate(
                        offspring[i - 1], offspring[i]
                    )
                    del offspring[i - 1].fitness.values
                    del offspring[i].fitness.values

            for i in range(len(offspring)):
                if random.random() < self.mut_prob:
                    (offspring[i],) = self.toolbox.mutate(offspring[i])
                    del offspring[i].fitness.values

            invalid = [ind for ind in offspring if not ind.fitness.valid]
            fitnesses = list(map(self.toolbox.evaluate, invalid))
            for ind, fit in zip(invalid, fitnesses):
                ind.fitness.values = fit

            population[:] = offspring
            halloffame.update(population)
            record = self.stats.compile(population)
            logbook.record(gen=gen, **record)

        self._population = population
        self._halloffame = halloffame
        self._logbook = logbook

        best_factors = []
        for i, ind in enumerate(halloffame):
            best_factors.append({
                "rank": i + 1,
                "expression": ind[0],
                "fitness": float(ind.fitness.values[0]),
            })

        fitness_history = []
        for record in logbook:
            fitness_history.append([record["max"], record["avg"], record["min"]])

        gen_stats = {
            "n_generations": self.n_generations,
            "population_size": self.population_size,
            "n_base_factors": len(self.base_factors),
        }

        return MiningResult(
            best_factors=best_factors,
            fitness_history=fitness_history,
            generation_stats=gen_stats,
            pareto_front=list(halloffame),
        )

    def get_population(self) -> list[Any]:
        return list(self._population) if self._population is not None else []

    def get_pareto_front(self) -> list[Any]:
        return list(self._halloffame) if self._halloffame is not None else []
