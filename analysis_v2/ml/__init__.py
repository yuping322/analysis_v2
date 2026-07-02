"""
analysis_v2.ml — ML 模型层 + 平台框架

整合自 autoresearch_ml_joinquant_factor_v2
- V2: 周度因子组合策略（因子家族、合成、规则、实时预测）
- V3: 日度 ML 策略（模型训练、滚动回测、组合优化）
- platform: 组合式策略组件框架

入口点:
    bridge.export_factors_to_csv()       — FactorAPI → ML 数据格式
    bridge_quality.screen_factors_with_quality_gate() — QualityGate 因子筛选
    bridge_backtest.compute_advanced_analytics() — 回测高级分析
    ml_config.MLConfig                   — 统一配置
    factor_combo.*                       — LightGBM factor combination
    platform.*                           — 组合式策略组件框架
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
