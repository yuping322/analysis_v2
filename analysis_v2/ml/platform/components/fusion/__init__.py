"""Fusion Components — 策略融合能力注入模块。

5 个级别的融合能力：
  L1: 因子层 — STR因子注入
  L2: 标签层 — 极端样本训练标签 (已在 LabelBuilder 中)
  L3: 加权层 — IC/IR 加权组合器
  L4: 训练层 — ExtremeSampleTrainer (ML 训练时只学极端样本)
  L5: 组合层 — 风险平价 / 逆波动率 / LedoitWolf 最小方差
"""

from analysis_v2.ml.platform.components.fusion.extreme_trainer import (
    ExtremeSampleTrainer,
)
from analysis_v2.ml.platform.components.fusion.portfolio_combiners import (
    InverseVolCombiner,
    LedoitWolfMinVarianceOptimizer,
    RiskParityCombiner,
)
from analysis_v2.ml.platform.components.fusion.str_adapter import STRFactorComponent
from analysis_v2.ml.platform.components.fusion.weighted_combiners import (
    ICWeightedCombiner,
    IRWeightedCombiner,
    RollingICWeightedCombiner,
)

FUSION_COMPONENTS = [
    STRFactorComponent(),
    ICWeightedCombiner(),
    IRWeightedCombiner(),
    RollingICWeightedCombiner(),
    ExtremeSampleTrainer(),
    InverseVolCombiner(),
    RiskParityCombiner(),
    LedoitWolfMinVarianceOptimizer(),
]

__all__ = [
    "FUSION_COMPONENTS",
    "ExtremeSampleTrainer",
    "ICWeightedCombiner",
    "IRWeightedCombiner",
    "InverseVolCombiner",
    "LedoitWolfMinVarianceOptimizer",
    "RiskParityCombiner",
    "RollingICWeightedCombiner",
    "STRFactorComponent",
]
