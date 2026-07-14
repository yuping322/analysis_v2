"""Strategy config — unified StrategyMeta dataclass and V4 combined-strategy config.

StrategyMeta is the single source of truth for all strategy definitions.
It merges the former ``strategies/config.py::StrategyMeta`` (lightweight metadata)
and ``backtesting/strategies/registry.py::StrategyMetadata`` (executable registry)
into one dataclass with all fields.

Fields:
    name            — unique strategy identifier (required)
    display         — human-readable display name
    group           — logical group (baseline / new_factor / production / legacy / …)
    weights         — factor name → weight mapping
    description     — free-text description
    factors_needed  — factor names this strategy depends on
    holding_periods — typical holding periods (["5d","10d","20d"])
    version         — semver string (default "1.0.0")
    strategy_class  — fully-qualified class path for executable strategies; "" means metadata-only
    author          — author attribution
    tags            — free-form tags for filtering
    config          — extra configuration dict
    created_at      — ISO timestamp of first registration
    updated_at      — ISO timestamp of last update
    status          — lifecycle: "active" | "archived"
    stop_loss_config — serialized StopLossConfig or None
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from analysis_v2.core.config import CACHE_DIR, PROJECT_ROOT


@dataclass
class StrategyMeta:
    """Unified strategy metadata — single source of truth for all strategies."""

    name: str
    display: str = ""
    group: str = ""
    weights: dict[str, float] = field(default_factory=dict)
    description: str = ""
    # factors_needed defaults to keys of weights when not explicit
    factors_needed: list[str] | None = None
    holding_periods: list[str] | None = None

    # ── absorbed from former StrategyMetadata ──
    version: str = "1.0.0"
    strategy_class: str = ""  # "" = metadata-only, non-empty = executable
    author: str = ""
    tags: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    status: str = "active"
    stop_loss_config: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.factors_needed is None:
            self.factors_needed = list(self.weights.keys())
        if self.holding_periods is None:
            self.holding_periods = ["5d", "10d", "20d"]


@dataclass
class V4Config:
    v2_percentile: float = 0.7
    v3_percentile: float = 0.8
    top_k: int = 30
    weighting: str = "equal"
    min_stocks_after_v2: int = 50
    execution_lag: int = 1
    v2_factors_dir: str = ""
    v3_factors_dir: str = ""
    v3_models_dir: str = field(default_factory=lambda: str(CACHE_DIR / "ml_models" / "v3"))
    output_dir: str = field(default_factory=lambda: str(PROJECT_ROOT / "output" / "v4"))

    def __post_init__(self):
        if not 0 <= self.v2_percentile <= 1:
            raise ValueError(f"v2_percentile must be in [0,1], got {self.v2_percentile}")
        if not 0 <= self.v3_percentile <= 1:
            raise ValueError(f"v3_percentile must be in [0,1], got {self.v3_percentile}")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.execution_lag < 0:
            raise ValueError(f"execution_lag must be >= 0, got {self.execution_lag}")
        if self.weighting not in ("equal", "score_weighted"):
            raise ValueError(f"weighting must be 'equal' or 'score_weighted', got {self.weighting}")


DEFAULT_V4_CONFIG = V4Config()

__all__ = ["DEFAULT_V4_CONFIG", "StrategyMeta", "V4Config"]
