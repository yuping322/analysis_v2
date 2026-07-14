"""statistics.robustness — 稳健性主题包。

回答"是否过拟合、会不会衰减"，四个互补的检测器 + 一个衰减检测器：

- OverfittingDetector — 模型级 IS/OOS 交叉验证过拟合检测
- AntiOverfitDetector — 因子 IC 级 4 项统计稳健性检验（与 OverfittingDetector 互补）
- AdversarialValidator — 数据结构破坏后的对抗检验（标签置换等 4 项）
- compute_pbo / compute_pbo_monte_carlo — Bootstrap 重采样回测过拟合概率（PBO）
- DecayDetector — 因子 IC 随时间衰减检测
"""

from __future__ import annotations

from .adversarial import AdversarialValidator
from .anti_overfit import AntiOverfitDetector
from .decay_detection import DecayDetector, DecayLevel, DecayResult
from .overfitting import OverfittingDetector, purged_kfold_cv
from .pbo import compute_pbo, compute_pbo_monte_carlo

__all__ = [
    "AdversarialValidator",
    "AntiOverfitDetector",
    "DecayDetector",
    "DecayLevel",
    "DecayResult",
    "OverfittingDetector",
    "compute_pbo",
    "compute_pbo_monte_carlo",
    "purged_kfold_cv",
]
