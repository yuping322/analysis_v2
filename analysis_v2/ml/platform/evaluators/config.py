"""AlphaLabConfig — alpha_lab 顶层配置 dataclass。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class APlusCriteria:
    """A+ 复合判定阈值（所有条件 AND 通过）。

    支持 preset 快速配置：
      - "strict"   : 严格 A+ 标准（适合最终冠军筛选）
      - "balanced" : 平衡标准（适合 GA 挖掘后筛选）
      - "relaxed"  : 宽松标准（适合快速探索）
    """

    min_total_score: float = 85.0
    min_ir_per_year: float = 0.3
    min_anti_overfit_score: float = 75.0
    min_ic_half_life: float = 0.0
    min_pools_passed: int = 2
    max_complexity: int = 25
    min_pool_ir: float = 0.2
    min_nw_p_value: float = 0.05
    require_sign_consistency: bool = True
    require_yearly_no_reversal: bool = True

    @classmethod
    def from_preset(cls, preset: str = "balanced") -> "APlusCriteria":
        presets = {
            "strict": cls(
                min_total_score=90.0,
                min_ir_per_year=0.5,
                min_anti_overfit_score=75.0,
                min_ic_half_life=3.0,
                min_pools_passed=3,
                max_complexity=20,
                min_pool_ir=0.3,
                min_nw_p_value=0.01,
            ),
            "balanced": cls(),
            "relaxed": cls(
                min_total_score=75.0,
                min_ir_per_year=0.2,
                min_anti_overfit_score=50.0,
                min_ic_half_life=1.0,
                min_pools_passed=1,
                max_complexity=30,
                min_pool_ir=0.1,
                min_nw_p_value=0.10,
                require_sign_consistency=False,
                require_yearly_no_reversal=False,
            ),
        }
        return presets.get(preset, cls())


@dataclass
class AlphaLabConfig:
    """alpha_lab 顶层配置。

    默认针对 3 年 (2024+2025+2026) 中等规模 30-60 分钟运行。
    """

    years: tuple[int, ...] = (2024, 2025, 2026)
    train_years: tuple[int, ...] = (2024, 2025)
    oos_year: int = 2026

    population_size: int = 80
    n_generations: int = 25
    max_depth: int = 6
    top_k: int = 50
    corr_threshold: float = 0.7

    n_workers: int = 4
    winsorize: bool = True
    standardize: bool = True
    min_coverage: float = 0.6

    pools: list[str] = field(default_factory=lambda: ["HS300", "ZZ500", "ZZ1000", "ALL"])
    min_pools_passed: int = 3
    min_pool_ir: float = 0.3

    criteria_preset: str = "balanced"
    a_plus: APlusCriteria = field(default_factory=APlusCriteria)

    max_complexity: int = 20
    max_expression_nodes: int = 30

    top_k_base_factors: int = 0  # 0=全部, N=仅用 top-N 基础因子做 GA 种子
    subsample_top_n: int = 0  # 0=不 subsample; >0 切到 top-N by market_cap
    output_dir: Path | None = None
    cache_to_parquet: bool = True

    seed: int = 42

    def __post_init__(self) -> None:
        if self.criteria_preset != "custom":
            self.a_plus = APlusCriteria.from_preset(self.criteria_preset)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "years": list(self.years),
            "train_years": list(self.train_years),
            "oos_year": self.oos_year,
            "population_size": self.population_size,
            "n_generations": self.n_generations,
            "max_depth": self.max_depth,
            "top_k": self.top_k,
            "corr_threshold": self.corr_threshold,
            "n_workers": self.n_workers,
            "winsorize": self.winsorize,
            "standardize": self.standardize,
            "min_coverage": self.min_coverage,
            "pools": list(self.pools),
            "min_pools_passed": self.min_pools_passed,
            "min_pool_ir": self.min_pool_ir,
            "max_complexity": self.max_complexity,
            "max_expression_nodes": self.max_expression_nodes,
            "cache_to_parquet": self.cache_to_parquet,
            "seed": self.seed,
            "subsample_top_n": self.subsample_top_n,
            "top_k_base_factors": self.top_k_base_factors,
            "criteria_preset": self.criteria_preset,
            "a_plus": {
                "min_total_score": self.a_plus.min_total_score,
                "min_ir_per_year": self.a_plus.min_ir_per_year,
                "min_anti_overfit_score": self.a_plus.min_anti_overfit_score,
                "min_ic_half_life": self.a_plus.min_ic_half_life,
                "min_pools_passed": self.a_plus.min_pools_passed,
                "max_complexity": self.a_plus.max_complexity,
                "min_pool_ir": self.a_plus.min_pool_ir,
                "min_nw_p_value": self.a_plus.min_nw_p_value,
                "require_sign_consistency": self.a_plus.require_sign_consistency,
                "require_yearly_no_reversal": self.a_plus.require_yearly_no_reversal,
            },
        }
        return d


DEFAULT_CONFIG = AlphaLabConfig()
