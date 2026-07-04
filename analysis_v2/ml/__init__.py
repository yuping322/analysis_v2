"""
analysis_v2.ml — (DEPRECATED) ML 模型层

主干已迁移到 analysis_v2.ml.platform。
所有新开发应使用 analysis_v2.ml.platform 组件框架（唯一入口）。

以下入口点保留以供现有脚本引用，但不再开发：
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
