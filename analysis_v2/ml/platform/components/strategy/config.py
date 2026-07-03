"""Strategy config — V4 combined-strategy config and StrategyMeta registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from analysis_v2.core.config import CACHE_DIR, PROJECT_ROOT


class StrategyMeta:
    """Strategy metadata — mirrors scripts/strategy_a/src/strategy_definitions.py.

    Attributes:
        name: Strategy ID (e.g. "S4_Composite").
        display: Human-readable display name.
        group: Strategy group — "baseline" | "new_factor" | "single".
        weights: Factor name → weight mapping.
        description: Optional strategy description.
        factors_needed: Factor dependency list.
        holding_periods: Recommended holding periods (e.g., "5d", "10d", "20d").
    """

    def __init__(
        self,
        name: str,
        display: str,
        group: str,
        weights: Dict[str, float],
        description: str = "",
        factors_needed: List[str] | None = None,
        holding_periods: List[str] | None = None,
    ):
        self.name = name
        self.display = display
        self.group = group
        self.weights = weights
        self.description = description
        self.factors_needed = factors_needed or list(weights.keys())
        self.holding_periods = holding_periods or ["5d", "10d", "20d"]


@dataclass
class V4Config:
    """v2(周级) + v3(天级) 联合择时策略配置。

    Attributes:
        v2_percentile: v2 周级百分位阈值 (0~1), ≥此值才进入候选。
        v3_percentile: v3 天级百分位阈值 (0~1), ≥此值才进入候选。
        top_k: 最终持仓数量。
        weighting: 权重方案, 'equal' 或 'score_weighted'。
        min_stocks_after_v2: v2 过滤后最低保留股票数, 防止过滤过严。
        execution_lag: T+N 执行。
        v2_factors_dir: v2 周度因子目录, 空则用 v2 默认。
        v3_factors_dir: v3 天度因子目录, 空则用 v3 默认。
        v3_models_dir: v3 模型目录, 空则用默认。
        output_dir: 输出目录。
    """

    v2_percentile: float = 0.7
    v3_percentile: float = 0.8
    top_k: int = 30
    weighting: str = "equal"
    min_stocks_after_v2: int = 50
    execution_lag: int = 1

    v2_factors_dir: str = ""
    v3_factors_dir: str = ""
    v3_models_dir: str = field(
        default_factory=lambda: str(CACHE_DIR / "ml_models" / "v3")
    )
    output_dir: str = field(default_factory=lambda: str(PROJECT_ROOT / "output" / "v4"))

    def __post_init__(self):
        if not 0 <= self.v2_percentile <= 1:
            raise ValueError(
                f"v2_percentile must be in [0,1], got {self.v2_percentile}"
            )
        if not 0 <= self.v3_percentile <= 1:
            raise ValueError(
                f"v3_percentile must be in [0,1], got {self.v3_percentile}"
            )
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.execution_lag < 0:
            raise ValueError(f"execution_lag must be >= 0, got {self.execution_lag}")
        if self.weighting not in ("equal", "score_weighted"):
            raise ValueError(
                f"weighting must be 'equal' or 'score_weighted', got {self.weighting}"
            )


DEFAULT_V4_CONFIG = V4Config()

__all__ = ["DEFAULT_V4_CONFIG", "StrategyMeta", "V4Config"]
