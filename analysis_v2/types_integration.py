"""Integration module type definitions and interface contracts.

Shared types for backtesting, mining, generation, formula, portfolio, and strategies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import pandas as pd

if TYPE_CHECKING:
    import numpy as np


# ── Result Dataclasses ─────────────────────────────────────────────────


@dataclass
class BacktestResult:
    total_return: float
    annual_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    equity_curve: list[float]
    trades: int = 0
    calmar_ratio: float = 0.0
    volatility: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class MiningResult:
    best_factors: list[dict[str, Any]]
    fitness_history: list[list[float]]
    generation_stats: dict[str, Any] = field(default_factory=dict)
    pareto_front: list[Any] = field(default_factory=list)
    elapsed_seconds: float = 0.0


@dataclass
class GenerationResult:
    expressions: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)
    total_generated: int = 0


@dataclass
class CompilationResult:
    ast: Any = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    is_valid: bool = True


# ── ABC Interfaces ─────────────────────────────────────────────────────


class BacktestEngine(ABC):
    @abstractmethod
    def run(self, data: pd.DataFrame, factor: pd.Series | pd.DataFrame, **kwargs) -> BacktestResult:
        ...

    @abstractmethod
    def get_metrics(self, result: BacktestResult) -> dict[str, float]:
        ...

    @abstractmethod
    def get_equity_curve(self, result: BacktestResult) -> pd.Series:
        ...


class FactorMiner(ABC):
    @abstractmethod
    def mine(self, base_factors: list[str], data: pd.DataFrame, **kwargs) -> MiningResult:
        ...

    @abstractmethod
    def get_population(self) -> list[Any]:
        ...

    @abstractmethod
    def get_pareto_front(self) -> list[Any]:
        ...


class FactorGenerator(ABC):
    @abstractmethod
    def generate(self, base_factors: list[str], **kwargs) -> GenerationResult:
        ...

    @abstractmethod
    def get_expressions(self) -> list[str]:
        ...


class FormulaCompiler(ABC):
    @abstractmethod
    def compile(self, expression: str) -> CompilationResult:
        ...

    @abstractmethod
    def validate(self, expression: str) -> tuple[bool, list[str], list[str]]:
        ...


# ── Protocol Interfaces (structural subtyping) ─────────────────────────


class StrategyProtocol(Protocol):
    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series: ...
    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series: ...


class DataSourceProtocol(Protocol):
    def get_ohlcv(self, symbols: list[str], start: str, end: str) -> pd.DataFrame: ...
    def get_factor(self, factor_name: str, symbols: list[str], start: str, end: str) -> pd.Series: ...
