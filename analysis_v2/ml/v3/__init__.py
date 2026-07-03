"""
DEPRECATED — 功能已迁移到 ``analysis_v2.ml.platform``。

V3 代码保留以供现有的运行脚本引用，但不再开发。
所有新开发应使用 ``analysis_v2.ml.platform`` 组件框架。

迁移状态：
- ML 训练/推理/label/特征存储 → 已复制到 ``platform.ml.v3_ml``
- 价量因子 → 已复制到 ``platform.ml.v3_ml.factors``
- 回测引擎/规则/评估 → 尚未迁移（Phase 2+）
"""

from __future__ import annotations

from analysis_v2.ml.v3.common.config import DailyConfig
from analysis_v2.ml.v3.factors.factor_registry import FactorRegistry as V3FactorRegistry
from analysis_v2.ml.v3.ml.feature_store import FeatureStore
from analysis_v2.ml.v3.ml.model_training import TrainingConfig, TrainingResult
from analysis_v2.ml.v3.portfolio.position_manager import PositionManager

__all__ = [
    "DailyConfig",
    "FeatureStore",
    "PositionManager",
    "TrainingConfig",
    "TrainingResult",
    "V3FactorRegistry",
]
