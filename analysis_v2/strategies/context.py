"""StrategyContext + RuntimeProviders — the runtime seam for declarative strategies.

Per tech spec §4, both the declarative compiler and the algorithm-strategy
adapter use this same context. The kernel code never creates its own
``FactorCache`` / ML model / panel provider — all dependencies are injected.

Layering rule (tech spec §3.6): strategy layer must NOT import
``analysis_v2.ml.platform``. ML score panels are injected as data; the
strategy layer does not instantiate or run ML models.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import pandas as pd

# ═══════════════════════════════════════════════════════════════════════════
# As-of meta (PIT)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class AsOfMeta:
    """Point-in-time metadata snapshot.

    Provides date-indexed queries (NOT a "latest snapshot DataFrame"); the
    PIT provider returns the value as of ``date``.
    """

    date: pd.Timestamp


# ═══════════════════════════════════════════════════════════════════════════
# Provider protocols (M5 prerequisites — stubbed here, real impl deferred)
# ═══════════════════════════════════════════════════════════════════════════


@runtime_checkable
class UniverseProvider(Protocol):
    """As-of universe provider (M5 prerequisite)."""

    def members(self, date: pd.Timestamp, universe_name: str) -> set[str]: ...


@runtime_checkable
class SecurityStatusProvider(Protocol):
    """As-of ST / listing / delisting status (M5 prerequisite)."""

    def at(self, date: pd.Timestamp) -> pd.Series:  # symbol -> status code
        ...


@runtime_checkable
class IndustryProvider(Protocol):
    """As-of industry classification (M5 prerequisite)."""

    def at(
        self, date: pd.Timestamp, level: int
    ) -> pd.Series:  # symbol -> industry code
        ...


@runtime_checkable
class BenchmarkProvider(Protocol):
    """As-of benchmark/index weights and bucket membership (T5)."""

    def weights(
        self, date: pd.Timestamp, index_code: str
    ) -> pd.Series:  # symbol -> weight
        ...

    def buckets(
        self, date: pd.Timestamp, index_code: str
    ) -> pd.Series:  # symbol -> bucket label
        ...


# ═══════════════════════════════════════════════════════════════════════════
# StrategyContext
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class StrategyContext:
    """Runtime context passed to every strategy execution.

    Required:
        factor_panels  — {factor_name: DataFrame(date x symbol)}
        close_panel    — DataFrame(date x symbol) of close prices

    Optional:
        market_panels   — {panel_name: DataFrame(date x symbol)} for overlays
                          (e.g. near_limit_up, breadth)
        returns_panel   — forward-return panel (default: ``close.pct_change(-1).shift(-1)``)
        as_of_meta      — AsOfMeta snapshot for the run window
        regime_labels   — pd.Series(date -> label) for regime-cash overlay
        breadth_panels  — {metric_name: Series(date -> value)} for breadth overlay
        universe_provider / industry_provider / security_status_provider —
                          M5 PIT data contracts (None if not yet landed)
        benchmark_provider — T5 PIT benchmark weights/buckets contract
                          (None if not yet landed)
    """

    factor_panels: dict[str, pd.DataFrame]
    close_panel: pd.DataFrame
    market_panels: dict[str, pd.DataFrame] = field(default_factory=dict)
    returns_panel: pd.DataFrame | None = None
    as_of_meta: AsOfMeta | None = None
    regime_labels: pd.Series | None = None
    breadth_panels: dict[str, pd.Series] = field(default_factory=dict)
    universe_provider: UniverseProvider | None = None
    industry_provider: IndustryProvider | None = None
    security_status_provider: SecurityStatusProvider | None = None
    benchmark_provider: BenchmarkProvider | None = None

    def derived_returns(self) -> pd.DataFrame:
        """Compute forward returns if not injected.

        Convention: ``returns.loc[d] = (close.loc[d+1] / close.loc[d]) - 1``
        (i.e. today's score predicts tomorrow's return).
        """
        if self.returns_panel is not None:
            return self.returns_panel
        return self.close_panel.pct_change(fill_method=None).shift(-1)


# ═══════════════════════════════════════════════════════════════════════════
# RuntimeProviders — higher-level facade
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class RuntimeProviders:
    """Bundle of providers for the compiler / algorithm adapter.

    Today this only wraps ``StrategyContext``. Over time it may grow
    explicit slots for ML model registry, regime provider, etc.
    """

    context: StrategyContext
    factor_cache_factory: Callable[[], Any] | None = None


__all__ = [
    "AsOfMeta",
    "BenchmarkProvider",
    "IndustryProvider",
    "RuntimeProviders",
    "SecurityStatusProvider",
    "StrategyContext",
    "UniverseProvider",
]
