"""statistics.robustness — 稳健性主题包。

回答"是否过拟合、会不会衰减"，四个互补的检测器 + 一个衰减检测器 + IC 级 walk-forward：

- OverfittingDetector — 模型级 IS/OOS 交叉验证过拟合检测
- AntiOverfitDetector — 因子 IC 级 4 项统计稳健性检验（与 OverfittingDetector 互补）
- AdversarialValidator — 数据结构破坏后的对抗检验（标签置换等 4 项）
- compute_pbo / compute_pbo_monte_carlo — Bootstrap 重采样回测过拟合概率（PBO）
- DecayDetector — 因子 IC 随时间衰减检测
- WalkForwardSplitter / run_walk_forward_ic — IC 级 walk-forward 切分与评估
  （因子筛选/发证用；回测级见 backtesting/walk_forward.py，
  模型训练级见 ml/pipelines/walk_forward.py）
"""

from __future__ import annotations

from .adversarial import AdversarialValidator
from .anti_overfit import AntiOverfitDetector
from .decay_detection import DecayDetector, DecayLevel, DecayResult
from .overfitting import OverfittingDetector, purged_kfold_cv
from .pbo import compute_pbo, compute_pbo_monte_carlo
from .walk_forward_ic import (
    ICSplitResult,
    WalkForwardICReport,
    WalkForwardSplit,
    WalkForwardSplitter,
    run_walk_forward_ic,
)

__all__ = [
    "AdversarialValidator",
    "AntiOverfitDetector",
    "DecayDetector",
    "DecayLevel",
    "DecayResult",
    "ICSplitResult",
    "OverfittingDetector",
    "WalkForwardICReport",
    "WalkForwardSplit",
    "WalkForwardSplitter",
    "compute_pbo",
    "compute_pbo_monte_carlo",
    "purged_kfold_cv",
    "run_walk_forward_ic",
]
