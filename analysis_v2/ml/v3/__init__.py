"""
DEPRECATED — 功能已迁移到 analysis_v2.ml.platform。

v3_FMT 代码保留以供现有的运行脚本引用，但不再开发。
所有新开发应使用 analysis_v2.ml.platform 组件框架。
"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.ml.v3 is deprecated. Use analysis_v2.ml.platform instead.",
    DeprecationWarning,  # 截止 2026-08 迭代删除
    stacklevel=2,
)


from analysis_v2.ml.v3.common.config import DailyConfig
from analysis_v2.ml.v3.factors.factor_registry import FactorRegistry as V3FactorRegistry
from analysis_v2.ml.v3.ml.feature_store import FeatureStore
from analysis_v2.ml.v3.ml.model_training import TrainingConfig, TrainingResult
from analysis_v2.ml.v3.portfolio.position_manager import PositionManager

__all__ = [
    'DailyConfig',
    'FeatureStore',
    'PositionManager',
    'TrainingConfig',
    'TrainingResult',
    'V3FactorRegistry',
]

