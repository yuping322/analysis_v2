"""
analysis_v2.ml — (DEPRECATED) ML 模型层

主干已迁移到 analysis_v2.ml.platform，所有新开发应使用 platform 组件框架（唯一入口）。
bridge / train_lightgbm / train_commercial_factors 已删除。
factor_combo 和 ml_config 保留但不再开发，后续迭代将迁移至 platform。

New infrastructure (P0 fix):
    MLDataLoader   — 统一数据加载，替代 47+ 手动 parquet/CSV 遍历
    ModelRegistry  — 版本管理模型持久化
    ModelEntry     — 模型元数据 dataclass
"""

# Note (Bug 27): For cross-sectional long/short strategies, monotonic transforms
# (rank, zscore, abs(rank)) produce identical backtest metrics. This is expected
# behavior. To compare transforms meaningfully, use a non-rank-based strategy or
# compare with directional exposure.

from __future__ import annotations

from analysis_v2.ml.data_loader import MLDataLoader
from analysis_v2.ml.model_registry import ModelEntry, ModelRegistry
from analysis_v2.ml.platform import Context, Lifecycle, PipelineBuilder, registry

__all__ = [
    "Context",
    "Lifecycle",
    "MLDataLoader",
    "ModelEntry",
    "ModelRegistry",
    "PipelineBuilder",
    "registry",
]
