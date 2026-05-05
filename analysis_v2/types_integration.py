"""Integration module type definitions and interface contracts.

Shared types for backtesting, mining, generation, formula, portfolio, and strategies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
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

    # Benchmark comparison
    benchmark_returns: list[float] = field(default_factory=list)
    alpha: float = 0.0
    beta: float = 0.0
    information_ratio: float = 0.0
    tracking_error: float = 0.0
    up_capture: float = 0.0
    down_capture: float = 0.0
    treynor_ratio: float = 0.0
    relative_drawdown: float = 0.0

    # Period breakdown
    monthly_returns: dict[str, float] = field(default_factory=dict)
    yearly_returns: dict[str, float] = field(default_factory=dict)
    monthly_win_rate: float = 0.0
    best_month: tuple[str, float] = ("", 0.0)
    worst_month: tuple[str, float] = ("", 0.0)

    # Rolling metrics
    rolling_sharpe: list[float] = field(default_factory=list)
    rolling_volatility: list[float] = field(default_factory=list)
    rolling_drawdown: list[float] = field(default_factory=list)
    rolling_win_rate: list[float] = field(default_factory=list)
    rolling_dates: list[str] = field(default_factory=list)

    # Trade analysis
    trade_analysis: dict[str, Any] = field(default_factory=dict)

    # Monitoring alerts
    monitoring_alerts: list[dict[str, Any]] = field(default_factory=list)

    # Statistical tests
    sharpe_ci_lower: float = 0.0
    sharpe_ci_upper: float = 0.0
    annual_return_ci_lower: float = 0.0
    annual_return_ci_upper: float = 0.0
    return_t_stat: float = 0.0
    return_p_value: float = 0.0

    # Metadata
    backtest_id: str = ""
    timestamp: str = ""
    run_config: dict[str, Any] = field(default_factory=dict)
    equity_dates: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BacktestResult:
        return cls(**data)

    def save(self, path: str | Path, fmt: str = "json") -> None:
        import json
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if fmt == "json":
            path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BacktestResult:
        import json
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def report(self) -> str:
        from analysis_v2.reporting.markdown_report import MarkdownReportGenerator
        return MarkdownReportGenerator(self).generate()


@dataclass
class MiningResult:
    best_factors: list[dict[str, Any]]
    fitness_history: list[list[float]]
    generation_stats: dict[str, Any] = field(default_factory=dict)
    pareto_front: list[Any] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    diversity_history: list[float] = field(default_factory=list)
    early_stopped: bool = False
    stagnation_count: int = 0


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
