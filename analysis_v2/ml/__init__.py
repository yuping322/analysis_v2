"""
analysis_v2.ml — (DEPRECATED) ML 模型层

主干已迁移到 analysis_v2.ml.platform，所有新开发应使用 platform 组件框架（唯一入口）。
bridge / train_lightgbm / train_commercial_factors 已删除。
factor_combo 和 ml_config 保留但不再开发，后续迭代将迁移至 platform。
"""

from __future__ import annotations

from analysis_v2.ml.platform import Context, Lifecycle, PipelineBuilder, registry

__all__ = ["Context", "Lifecycle", "PipelineBuilder", "registry"]
