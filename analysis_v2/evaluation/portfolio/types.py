"""portfolio 评估模块 — 类型定义

子因子方向:
- "long"   因子值越大越偏多头（如 dividend_yield），直接加权和
- "short"  因子值越大越偏空头（如 volatility_60），需在 builder 中取反
- "auto"   留作接口占位；目前等价于 long，必要时由 evaluate.py 按 IC 符号自动取反
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

Direction = Literal["long", "short", "auto"]


@dataclass(frozen=True)
class SubFactor:
    """单个子因子在维度内的配置。"""

    name: str
    weight: float
    direction: Direction = "long"
    sub_dimension: str = ""  # 可选：所属子维度（用于报告分组）


@dataclass(frozen=True)
class Dimension:
    """一个组合维度的完整配置。"""

    name: str
    display_name: str
    description: str
    sub_factors: tuple[SubFactor, ...]

    def total_weight(self, direction: Direction | None = None) -> float:
        if direction is None:
            return sum(sf.weight for sf in self.sub_factors)
        return sum(
            sf.weight for sf in self.sub_factors if sf.direction == direction
        )

    def sub_factor_names(self) -> list[str]:
        return [sf.name for sf in self.sub_factors]


@dataclass
class BuildResult:
    """build_dimension_panel 的产物。"""

    dimension: str
    panel: pd.DataFrame  # date × symbol，组合后的截面得分
    sub_panels: dict[str, pd.DataFrame] = field(default_factory=dict)
    n_dates: int = 0
    n_symbols: int = 0
    n_subfactors: int = 0
    missing_subfactors: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0


@dataclass
class EvaluateResult:
    """evaluate_dimension 的产物（IC + 分组收益等）。"""

    dimension: str
    n_dates: int
    n_symbols: int
    ic_mean: float
    ic_std: float
    ic_ir: float
    ic_pos_ratio: float
    ic_pvalue: float
    spread_mean: float
    annualized_spread: float
    spread_t_stat: float
    max_drawdown: float
    turnover: float
    score: float
    subfactor_correlation: pd.DataFrame | None = None
    near_collinear_pairs: list[tuple[str, str, float]] = field(default_factory=list)
    elapsed_s: float = 0.0
