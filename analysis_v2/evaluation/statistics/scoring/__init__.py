"""statistics.scoring — 打分 / 归类主题包。

回答"怎么打分、怎么归类"：综合评分与因子筛选（scoring）、时序衰减感知评分
（temporal_scoring）、股票池筛选（pool_selection）、因子→维度映射
（dimension_mapping）、因子家族分类（family_map）。
"""

from __future__ import annotations

from .dimension_mapping import (
    batch_map,
    batch_map_precise,
    classify_factor_to_dimensions,
    get_all_dims,
    map_factor_to_dimensions,
    precise_map_factor,
)
from .family_map import (
    ALL_FACTORS,
    FACTOR_TO_FAMILY,
    FAMILY_DECAY_SPEED,
    FAMILY_MAP,
    build_auto_family_map,
    classify_column,
    get_factor_family,
    get_family_factors,
    merge_family_maps,
    validate_family_map,
)
from .pool_selection import (
    PoolSelectionConfig,
    PoolSelectionResult,
    coverage_filter,
    score_pool,
    select_top_n,
)
from .scoring import (
    FactorScorer,
    FactorSelector,
    compute_ic_weight,
    get_grade,
    rank_factors,
)
from .temporal_scoring import (
    CompositeScoreResult,
    TemporalScoreConfig,
    compute_dynamic_weights,
    compute_temporal_score,
)
from .temporal_scoring import FactorScore as TemporalFactorScore

__all__ = [
    "ALL_FACTORS",
    "FACTOR_TO_FAMILY",
    "FAMILY_DECAY_SPEED",
    "FAMILY_MAP",
    "CompositeScoreResult",
    "FactorScorer",
    "FactorSelector",
    "PoolSelectionConfig",
    "PoolSelectionResult",
    "TemporalFactorScore",
    "TemporalScoreConfig",
    "batch_map",
    "batch_map_precise",
    "build_auto_family_map",
    "classify_column",
    "classify_factor_to_dimensions",
    "compute_dynamic_weights",
    "compute_ic_weight",
    "compute_temporal_score",
    "coverage_filter",
    "get_all_dims",
    "get_factor_family",
    "get_family_factors",
    "get_grade",
    "map_factor_to_dimensions",
    "merge_family_maps",
    "precise_map_factor",
    "rank_factors",
    "score_pool",
    "select_top_n",
    "validate_family_map",
]
