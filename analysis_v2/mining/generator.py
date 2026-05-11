"""Factor generator — combinatorial factor expression generation."""

from __future__ import annotations

import random
from itertools import combinations


class FactorGenerator:
    """Generates factor expressions through binary combinations,
    statistical transforms, and indicator-based combinations."""

    def __init__(self):
        self.operators = {
            "+": "add",
            "-": "sub",
            "*": "mul",
            "/": "div",
            "**": "pow",
        }

        self.statistics = {
            "rank": "rank",
            "zscore": "zscore",
            "mean": "mean",
            "std": "std",
            "max": "max",
            "min": "min",
            "median": "median",
            "skew": "skew",
            "kurtosis": "kurtosis",
            "diff": "diff",
            "pct_change": "pct_change",
            "log": "log",
            "abs": "abs",
            "sqrt": "sqrt",
        }

        self.indicators = {
            "SMA": "simple moving average",
            "EMA": "exponential moving average",
            "RSI": "relative strength index",
            "MACD": "MACD",
            "BBANDS": "bollinger bands",
        }

    def generate_binary_combinations(
        self,
        base_factors: list[str],
        max_depth: int = 2,
        max_combinations: int = 100,
    ) -> list[str]:
        """Generate binary operator combinations of base factors."""
        expressions: list[str] = []
        if len(base_factors) < 2:
            return expressions

        for f1, f2 in combinations(base_factors, 2):
            for op in self.operators:
                expr = f"({f1} {op} {f2})"
                expressions.append(expr)

        if max_depth >= 2 and len(base_factors) >= 3:
            n_extra = min(max_combinations // 2, 50)
            for _ in range(n_extra):
                selected = random.sample(base_factors, min(3, len(base_factors)))
                ops = random.sample(list(self.operators.keys()), 2)
                expr = (
                    f"(({selected[0]} {ops[0]} {selected[1]}) {ops[1]} {selected[2]})"
                )
                expressions.append(expr)

        return expressions[:max_combinations]

    def generate_statistical_transforms(
        self,
        base_factors: list[str],
        window_sizes: list[int] | None = None,
        max_combinations: int = 100,
    ) -> list[str]:
        """Generate statistical transforms of base factors."""
        if window_sizes is None:
            window_sizes = [5, 10, 20, 60]

        expressions: list[str] = []

        window_funcs = {"mean", "std", "max", "min", "median", "skew", "kurtosis"}
        special_funcs = {"zscore", "rank", "log", "sqrt", "exp"}

        for factor in base_factors:
            for stat_name in self.statistics:
                if stat_name in window_funcs:
                    for w in window_sizes:
                        expr = f"({factor}.rolling({w}).{stat_name}())"
                        expressions.append(expr)
                elif stat_name == "zscore":
                    expr = (
                        f"(({factor} - {factor}.rolling(252).mean()) / "
                        f"({factor}.rolling(252).std() + 1e-8))"
                    )
                    expressions.append(expr)
                elif stat_name == "rank":
                    expr = f"({factor}.rank(pct=True))"
                    expressions.append(expr)
                elif stat_name == "diff":
                    expr = f"({factor}.diff())"
                    expressions.append(expr)
                elif stat_name == "pct_change":
                    expr = f"({factor}.pct_change())"
                    expressions.append(expr)
                elif stat_name == "log":
                    expr = f"log({factor})"
                    expressions.append(expr)
                elif stat_name == "abs":
                    expr = f"abs({factor})"
                    expressions.append(expr)
                elif stat_name == "sqrt":
                    expr = f"sqrt({factor})"
                    expressions.append(expr)

        return expressions[:max_combinations]

    def generate_indicator_combinations(
        self,
        base_factors: list[str],
        price_column: str = "close",
        max_combinations: int = 30,
    ) -> list[str]:
        """Generate indicator-based combinations with base factors."""
        expressions: list[str] = []

        for factor in base_factors:
            for indicator in self.indicators:
                if indicator == "SMA":
                    for w in [5, 10, 20, 60]:
                        expressions.append(f"({factor} / SMA({price_column}, {w}))")
                        expressions.append(f"({factor} - SMA({price_column}, {w}))")
                elif indicator == "EMA":
                    for w in [5, 10, 20, 60]:
                        expressions.append(f"({factor} / EMA({price_column}, {w}))")
                elif indicator == "RSI":
                    expressions.append(f"({factor} * RSI({price_column}, 14))")
                elif indicator == "MACD":
                    expressions.append(f"({factor} * MACD({price_column}))")
                elif indicator == "BBANDS":
                    for w in [20]:
                        expressions.append(f"({factor} - BBANDS({price_column}, {w}))")

        return expressions[:max_combinations]

    def generate_all(
        self,
        base_factors: list[str],
        max_combinations: int = 100,
    ) -> list[str]:
        """Run all generators and return combined expressions."""
        n_binary = int(max_combinations * 0.4)
        n_stat = int(max_combinations * 0.3)
        n_indicator = max_combinations - n_binary - n_stat

        exprs: list[str] = []
        exprs.extend(
            self.generate_binary_combinations(base_factors, max_combinations=n_binary)
        )
        exprs.extend(
            self.generate_statistical_transforms(base_factors, max_combinations=n_stat)
        )
        exprs.extend(
            self.generate_indicator_combinations(
                base_factors, max_combinations=n_indicator
            )
        )

        random.shuffle(exprs)
        return exprs[:max_combinations]
