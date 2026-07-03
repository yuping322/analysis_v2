"""
analysis_v2.ml — (DEPRECATED) ML 模型层

主干已迁移到 analysis_v2.ml.platform。
所有新开发应使用 analysis_v2.ml.platform 组件框架。

子包状态:
- platform/ — 新主干: 组合式策略组件框架
- v2/ — DEPRECATED 周度因子组合策略
- v3/ — DEPRECATED 日度 ML 策略
- v4/ — DEPRECATED 策略整合
- shared/ — v2/v3 共用工具(待迁移到 platform 即删除)

以下入口点保留以供现有脚本引用, 但不再开发:
    bridge.*                           — 集成对接
    factor_combo.*                     — LightGBM factor combination
    ml_config.MLConfig                 — 统一配置
"""

from __future__ import annotations

from analysis_v2.ml.factor_combo import (
    build_features,
    build_prediction_panel,
    compute_rank_ic_metrics,
    linear_composite,
    load_data,
)
from analysis_v2.ml.ml_config import MLConfig
from analysis_v2.ml.platform import (
    Context,
    Lifecycle,
    PipelineBuilder,
    registry,
)

__all__ = [
    "Context",
    "Lifecycle",
    "MLConfig",
    "PipelineBuilder",
    "build_features",
    "build_prediction_panel",
    "compute_rank_ic_metrics",
    "linear_composite",
    "load_data",
    "registry",
]
