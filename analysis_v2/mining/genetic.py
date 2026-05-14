"""Genetic algorithm factor mining engine — DEAP-based factor discovery."""

from __future__ import annotations

import ast
import logging
import random
import re
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic
from analysis_v2.core.types import MiningResult

logger = logging.getLogger(__name__)


_ALLOWED_NODES = frozenset({
    ast.Expression, ast.BinOp, ast.UnaryOp,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub,
    ast.Name, ast.Constant, ast.Load, ast.Call,
})

try:
    from deap import base, creator, tools

    DEAP_AVAILABLE = True
except ImportError:
    DEAP_AVAILABLE = False


WINDOW_OPTIONS = [3, 5, 10, 20, 30, 60, 120, 240]
UNARY_OPS = ["log", "sqrt", "abs", "rank", "zscore", "sign", "neg", "inv"]
ROLLING_OPS = [
    "sma", "ema", "std", "rsi", "macd", "momentum", "roc",
    "skew", "kurt", "min", "max", "delta", "boll",
]
BINARY_OPS = ["+", "-", "*", "/"]
COMPOSITE_WEIGHTS = {
    "ic_ir": 0.40,
    "ic_mean": 0.25,
    "ic_pos_ratio": 0.20,
    "complexity": 0.15,
}
IC_ROLLING_WINDOW = 20
MAX_NODES_PENALTY = 50


def _safe_log(x: pd.Series) -> pd.Series:
    return np.log(x.abs().clip(lower=1e-12))


def _safe_sqrt(x: pd.Series) -> pd.Series:
    return np.sqrt(x.clip(lower=0))


def _safe_rank(x: pd.Series) -> pd.Series:
    if x.notna().sum() < 2:
        return pd.Series(np.nan, index=x.index)
    return x.rank(pct=True)


def _safe_zscore(x: pd.Series) -> pd.Series:
    valid = x.notna().sum()
    if valid < 2:
        return pd.Series(np.nan, index=x.index)
    return (x - x.mean()) / (x.std() + 1e-12)


def _safe_sma(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=w // 2).mean()


def _safe_ema(x: pd.Series, w: int) -> pd.Series:
    return x.ewm(span=w, min_periods=w // 2).mean()


def _safe_std(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).std()


def _safe_rsi(x: pd.Series, w: int) -> pd.Series:
    d = x.diff()
    g = d.clip(lower=0).rolling(w, min_periods=max(1, w // 2)).mean()
    l = (-d.clip(upper=0)).rolling(w, min_periods=max(1, w // 2)).mean()
    return 100 - 100 / (1 + g / (l + 1e-12))


def _safe_macd(x: pd.Series, w: int) -> pd.Series:
    return x.ewm(span=w // 2, min_periods=1).mean() - x.ewm(span=w, min_periods=1).mean()


def _safe_momentum(x: pd.Series, w: int) -> pd.Series:
    return x - x.shift(w)


def _safe_roc(x: pd.Series, w: int) -> pd.Series:
    return x.pct_change(w, fill_method=None)


def _safe_skew(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).skew()


def _safe_kurt(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).kurt()


def _safe_min(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).min()


def _safe_max(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).max()


def _safe_delta(x: pd.Series, w: int) -> pd.Series:
    return x.diff(w)


def _safe_boll(x: pd.Series, w: int) -> pd.Series:
    m = _safe_sma(x, w)
    s = _safe_std(x, w)
    return (x - (m - 2 * s)) / ((m + 2 * s) - (m - 2 * s) + 1e-12)


def count_nodes(expr: str) -> int:
    tokens = re.findall(r"[a-zA-Z_]\w*|[-+*/()]|\d+\.?\d*", expr)
    return len(tokens)


def expr_depth(expr: str) -> int:
    max_depth = 0
    current = 0
    for ch in expr:
        if ch == "(":
            current += 1
            max_depth = max(max_depth, current)
        elif ch == ")":
            current -= 1
    return max_depth


class GeneticMiner:
    """DEAP-based genetic algorithm for automatic factor discovery.

    Uses genetic programming to evolve factor expressions, evaluating
    fitness based on a multi-objective composite score (IC_IR, abs(IC),
    IC positive ratio, complexity penalty).

    Supports single-stock time series and multi-stock (date x symbol)
    data formats. Includes early stopping, diversity tracking, and
    sample-based evaluation for large datasets.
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
        max_depth: int = 6,
        early_stop_patience: int = 5,
        eval_sample_ratio: float = 1.0,
        seed: int | None = 42,
    ):
        if not DEAP_AVAILABLE:
            raise ImportError(
                "DEAP not installed. Run: pip install analysis_v2[mining]"
            )

        self.base_factors = base_factors
        self.data = data
        self.return_column = return_column
        self.population_size = population_size
        self.n_generations = n_generations
        self.cx_prob = cx_prob
        self.mut_prob = mut_prob
        self.max_depth = max_depth
        self.early_stop_patience = early_stop_patience
        self.eval_sample_ratio = eval_sample_ratio
        self.seed = seed
        self.return_values = (
            data[return_column] if return_column in data.columns else None
        )
        self._returns_panel = None
        if self.return_values is not None and self._is_multi_stock():
            try:
                self._returns_panel = self.return_values.unstack()
            except Exception:
                pass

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
        """Generate a random factor expression individual."""
        if not self.base_factors:
            return creator.Individual(["close"])

        var_names = self.base_factors.copy()
        expr_type = random.choice(["single", "binary", "unary", "rolling"])

        if expr_type == "single":
            return creator.Individual([random.choice(var_names)])

        if expr_type == "unary":
            var = random.choice(var_names)
            op = random.choice(UNARY_OPS)
            return creator.Individual([f"{op}({var})"])

        if expr_type == "rolling":
            var = random.choice(var_names)
            op = random.choice(ROLLING_OPS)
            window = random.choice(WINDOW_OPTIONS)
            return creator.Individual([f"{op}({var}, {window})"])

        var1, var2 = (
            random.sample(var_names, 2)
            if len(var_names) >= 2
            else (var_names[0], var_names[0])
        )
        op = random.choice(BINARY_OPS)
        return creator.Individual([f"({var1} {op} {var2})"])

    def _is_multi_stock(self) -> bool:
        return isinstance(self.data.index, pd.MultiIndex)

    def _sample_data(self) -> pd.DataFrame:
        n_total = len(self.data)
        n_sample = max(20, int(n_total * self.eval_sample_ratio))
        if n_sample >= n_total:
            return self.data
        if self._is_multi_stock():
            dates = self.data.index.get_level_values(0).unique()
            n_dates = max(5, int(len(dates) * self.eval_sample_ratio))
            sampled_dates = random.sample(list(dates), n_dates)
            return self.data.loc[sampled_dates]
        idx = random.sample(list(range(n_total)), n_sample)
        return self.data.iloc[idx].sort_index()

    def _compute_expr(
        self, expr: str, data: pd.DataFrame | None = None
    ) -> pd.Series | None:
        data = data if data is not None else self.data
        safe_dict: dict[str, Any] = {}
        for col in data.columns:
            safe_dict[col] = data[col]
        safe_dict.update({
            "log": _safe_log,
            "sqrt": _safe_sqrt,
            "abs": np.abs,
            "rank": _safe_rank,
            "zscore": _safe_zscore,
            "sign": np.sign,
            "neg": lambda x: -x,
            "inv": lambda x: 1.0 / x.clip(lower=1e-12),
            "sma": _safe_sma,
            "ema": _safe_ema,
            "std": _safe_std,
            "rsi": _safe_rsi,
            "macd": _safe_macd,
            "momentum": _safe_momentum,
            "roc": _safe_roc,
            "skew": _safe_skew,
            "kurt": _safe_kurt,
            "min": _safe_min,
            "max": _safe_max,
            "delta": _safe_delta,
            "boll": _safe_boll,
        })

        if not safe_dict:
            return None

        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError:
            return None

        for node in ast.walk(tree):
            if type(node) not in _ALLOWED_NODES:
                return None
            if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
                return None

        try:
            result = eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, safe_dict)  # noqa: S307
            if isinstance(result, pd.Series):
                return result.replace([np.inf, -np.inf], np.nan)
            if isinstance(result, (int, float, np.number)):
                return pd.Series(float(result), index=data.index)
            return None
        except Exception:
            return None

    def _evaluate_fitness(self, individual):
        expr = individual[0]
        try:
            if self.eval_sample_ratio < 1.0:
                data = self._sample_data()
                return_values = (
                    data[self.return_column]
                    if self.return_column in data.columns
                    else None
                )
            else:
                data = self.data
                return_values = self.return_values

            factor_values = self._compute_expr(expr, data=data)
            if factor_values is None:
                individual.ic_mean = 0.0
                individual.ic_ir = 0.0
                individual.ic_positive_ratio = 0.0
                individual.complexity = 0
                individual.depth = 0
                return (0.0,)

            total_len = len(factor_values)
            valid_count = factor_values.notna().sum()
            if valid_count < max(20, int(total_len * 0.05)):
                individual.ic_mean = 0.0
                individual.ic_ir = 0.0
                individual.ic_positive_ratio = 0.0
                individual.complexity = count_nodes(expr)
                individual.depth = expr_depth(expr)
                return (0.0,)

            n_nodes = count_nodes(expr)
            depth = expr_depth(expr)
            complexity_penalty = min(1.0, n_nodes / MAX_NODES_PENALTY)
            if depth > self.max_depth:
                extra = 0.2 * (depth - self.max_depth)
                complexity_penalty = min(1.0, complexity_penalty + extra)

            if self._is_multi_stock():
                ic_mean_val, ic_ir_val, ic_pos_ratio = self._evaluate_multi_stock(
                    factor_values, data, return_values
                )
            else:
                ic_mean_val, ic_ir_val, ic_pos_ratio = self._evaluate_single_stock(
                    factor_values, return_values
                )

            if ic_mean_val is None:
                individual.ic_mean = 0.0
                individual.ic_ir = 0.0
                individual.ic_positive_ratio = 0.0
                individual.complexity = n_nodes
                individual.depth = depth
                return (0.0,)

            individual.ic_mean = ic_mean_val
            individual.ic_ir = ic_ir_val
            individual.ic_positive_ratio = ic_pos_ratio
            individual.complexity = n_nodes
            individual.depth = depth

            composite = self._composite_score(
                ic_mean_val, ic_ir_val, ic_pos_ratio, complexity_penalty
            )
            return (max(composite, -1e-6),)
        except Exception:
            individual.ic_mean = 0.0
            individual.ic_ir = 0.0
            individual.ic_positive_ratio = 0.0
            individual.complexity = 0
            individual.depth = 0
            return (0.0,)

    def _composite_score(
        self,
        ic_mean_val: float,
        ic_ir_val: float,
        ic_pos_ratio: float,
        complexity_penalty: float,
    ) -> float:
        score = (
            COMPOSITE_WEIGHTS["ic_ir"] * abs(ic_ir_val)
            + COMPOSITE_WEIGHTS["ic_mean"] * abs(ic_mean_val)
            + COMPOSITE_WEIGHTS["ic_pos_ratio"] * ic_pos_ratio
            + COMPOSITE_WEIGHTS["complexity"] * (1.0 - complexity_penalty)
        )
        if not pd.isna(score):
            return score
        logger.debug(
            "Composite score NaN for ic_mean=%.4f ic_ir=%.4f ic_pos=%.3f penalty=%.3f",
            ic_mean_val,
            ic_ir_val,
            ic_pos_ratio,
            complexity_penalty,
        )
        return -1e-6

    def _evaluate_multi_stock(
        self,
        factor_values: pd.Series,
        data: pd.DataFrame,
        return_values: pd.Series | None,
    ) -> tuple[float, float, float] | tuple[None, None, None]:
        if return_values is None:
            return None, None, None
        try:
            # Deduplicate index before unstack — duplicates cause unstack to
            # raise ValueError, which the except clause silently converts to 0.0
            # fitness.  The panel builder should guarantee no duplicates, but
            # this is a defense-in-depth measure.
            fv = factor_values
            if fv.index.duplicated().any():
                fv = fv[~fv.index.duplicated(keep="last")]
            factor_panel = fv.unstack()
            if self._returns_panel is not None:
                returns_panel = self._returns_panel
            else:
                rv = return_values
                if rv.index.duplicated().any():
                    rv = rv[~rv.index.duplicated(keep="last")]
                returns_panel = rv.unstack()
            ic_series = cross_sectional_ic(factor_panel, returns_panel)
        except Exception:
            return None, None, None

        valid = ic_series.dropna()
        if len(valid) < 10:
            return None, None, None

        ic_mean_val = float(valid.mean())
        ic_ir_val = float(valid.mean() / (valid.std() + 1e-8))
        ic_pos_ratio = float((valid > 0).mean())
        return ic_mean_val, ic_ir_val, ic_pos_ratio

    def _evaluate_single_stock(
        self, factor_values: pd.Series, return_values: pd.Series | None
    ) -> tuple[float, float, float] | tuple[None, None, None]:
        if return_values is None:
            return None, None, None

        aligned = pd.DataFrame(
            {
                "factor": factor_values,
                "return": return_values,
            }
        ).dropna()

        if len(aligned) < IC_ROLLING_WINDOW + 5:
            return None, None, None

        ic_series = []
        for i in range(IC_ROLLING_WINDOW, len(aligned)):
            w = aligned.iloc[i - IC_ROLLING_WINDOW : i]
            ic_val = w["factor"].corr(w["return"])
            if not pd.isna(ic_val):
                ic_series.append(ic_val)

        if len(ic_series) < 5:
            return None, None, None

        ic_arr = np.array(ic_series)
        ic_mean_val = float(np.mean(ic_arr))
        ic_ir_val = float(ic_mean_val / (np.std(ic_arr) + 1e-8))
        ic_pos_ratio = float(np.mean(ic_arr > 0))
        return ic_mean_val, ic_ir_val, ic_pos_ratio

    def _extract_swap_candidates(self, expr: str) -> list[str]:
        parts = set()
        for v in self.base_factors:
            if v in expr:
                parts.add(v)
        for func in UNARY_OPS + ROLLING_OPS:
            pattern = re.escape(func) + r"\("
            for m in re.finditer(pattern, expr):
                start = m.end()
                depth = 1
                i = start
                while i < len(expr) and depth > 0:
                    if expr[i] == "(":
                        depth += 1
                    elif expr[i] == ")":
                        depth -= 1
                    i += 1
                if depth == 0:
                    parts.add(expr[m.start() : i])
        return list(parts)

    def _crossover(self, ind1, ind2):
        """Subtree-aware crossover that swaps valid sub-expressions."""
        expr1, expr2 = ind1[0], ind2[0]
        parts1 = self._extract_swap_candidates(expr1)
        parts2 = self._extract_swap_candidates(expr2)

        if parts1 and parts2 and random.random() < 0.7:
            p1 = random.choice(parts1)
            p2 = random.choice(parts2)
            child1 = creator.Individual([expr1.replace(p1, p2, 1)])
            child2 = creator.Individual([expr2.replace(p2, p1, 1)])
            return (child1, child2)

        return (creator.Individual([expr2]), creator.Individual([expr1]))

    def _mutate(self, individual, indpb=0.2):
        """Mutate an individual by changing operators, variables, or windows."""
        expr = individual[0]
        var_names = self.base_factors.copy()

        for uop in UNARY_OPS:
            if uop in expr:
                if random.random() < indpb:
                    others = [o for o in UNARY_OPS if o != uop]
                    if others:
                        expr = expr.replace(uop, random.choice(others), 1)
                    break

        for rop in ROLLING_OPS:
            if rop in expr:
                if random.random() < indpb:
                    others = [o for o in ROLLING_OPS if o != rop]
                    if others:
                        expr = expr.replace(rop, random.choice(others), 1)
                    break

        for w in WINDOW_OPTIONS:
            sw = str(w)
            if sw in expr:
                if random.random() < indpb:
                    others = [x for x in WINDOW_OPTIONS if x != w]
                    if others:
                        expr = expr.replace(sw, str(random.choice(others)), 1)
                    break

        if random.random() < 0.3:
            for op in BINARY_OPS:
                if op in expr and random.random() < indpb:
                    others = [o for o in BINARY_OPS if o != op]
                    if others:
                        expr = expr.replace(op, random.choice(others), 1)
                    break

        if random.random() < 0.3 and var_names:
            for var in var_names:
                if var in expr and random.random() < indpb:
                    others = [v for v in var_names if v != var]
                    if others:
                        expr = expr.replace(var, random.choice(others), 1)
                    break

        return (creator.Individual([expr]),)

    def run(self) -> MiningResult:
        """Execute the genetic algorithm evolution."""
        if not self.base_factors:
            return MiningResult(best_factors=[], fitness_history=[])

        random.seed(self.seed)
        np.random.seed(self.seed)

        population = self.toolbox.population(n=self.population_size)
        fitnesses = list(map(self.toolbox.evaluate, population))
        for ind, fit in zip(population, fitnesses):
            ind.fitness.values = fit

        halloffame = tools.HallOfFame(10)
        halloffame.update(population)

        logbook = tools.Logbook()
        logbook.record(gen=0, **self.stats.compile(population))

        best_fitness = max(ind.fitness.values[0] for ind in population)
        stagnation_counter = 0
        diversity_history: list[float] = []
        best_per_gen: list[dict[str, Any]] = []
        early_stopped = False

        for gen in range(1, self.n_generations + 1):
            unique_exprs = len(set(ind[0] for ind in population))
            diversity = unique_exprs / len(population) if population else 0
            diversity_history.append(diversity)

            gen_best_idx = max(
                range(len(population)), key=lambda i: population[i].fitness.values[0]
            )
            gen_best_fit = float(population[gen_best_idx].fitness.values[0])
            best_per_gen.append(
                {
                    "generation": gen,
                    "expression": population[gen_best_idx][0],
                    "fitness": gen_best_fit,
                    "diversity": diversity,
                    "n_unique": unique_exprs,
                }
            )

            if gen_best_fit > best_fitness + 1e-8:
                best_fitness = gen_best_fit
                stagnation_counter = 0
            else:
                stagnation_counter += 1

            if stagnation_counter >= self.early_stop_patience:
                early_stopped = True
                logbook.record(gen=gen, **self.stats.compile(population))
                break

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

            if diversity < 0.2:
                n_inject = max(1, int(self.population_size * 0.1))
                indices = random.sample(
                    range(len(offspring)), min(n_inject, len(offspring))
                )
                for idx in indices:
                    new_ind = self.toolbox.individual()
                    new_ind.fitness.values = self.toolbox.evaluate(new_ind)
                    offspring[idx] = new_ind

            population[:] = offspring
            halloffame.update(population)
            record = self.stats.compile(population)
            logbook.record(gen=gen, **record)

        self._population = population
        self._halloffame = halloffame
        self._logbook = logbook

        best_factors = []
        for i, ind in enumerate(halloffame):
            entry: dict[str, Any] = {
                "rank": i + 1,
                "expression": ind[0],
                "fitness": float(ind.fitness.values[0]),
            }
            if hasattr(ind, "ic_ir"):
                entry["ic_ir"] = float(ind.ic_ir)
                entry["ic_mean"] = float(ind.ic_mean)
                entry["ic_positive_ratio"] = float(ind.ic_positive_ratio)
                entry["complexity"] = int(ind.complexity)
                entry["depth"] = int(ind.depth)
            best_factors.append(entry)

        fitness_history = []
        for record in logbook:
            fitness_history.append([record["max"], record["avg"], record["min"]])

        gen_stats = {
            "n_generations": gen,
            "population_size": self.population_size,
            "n_base_factors": len(self.base_factors),
            "max_depth": self.max_depth,
            "early_stop_patience": self.early_stop_patience,
            "eval_sample_ratio": self.eval_sample_ratio,
        }

        return MiningResult(
            best_factors=best_factors,
            fitness_history=fitness_history,
            generation_stats=gen_stats,
            pareto_front=list(halloffame),
            diversity_history=diversity_history,
            early_stopped=early_stopped,
            stagnation_count=stagnation_counter,
        )

    def get_population(self) -> list[Any]:
        return list(self._population) if self._population is not None else []

    def get_pareto_front(self) -> list[Any]:
        return list(self._halloffame) if self._halloffame is not None else []
