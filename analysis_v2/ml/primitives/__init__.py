"""
.. module:: analysis_v2.ml.primitives
    :platform: Unix, Windows
    :synopsis: ML 原始计算模块——可直接在 ML pipeline 中引用的独立预处理器。

包含三个核心模块：

1. ``kalman_preprocessor``
    Kalman 滤波去噪。逐股票对因子序列做 1D Kalman smoother。
    波动率类因子平均 ΔIC +0.0443。

2. ``extreme_label_builder``
    极端样本训练标签。只保留截面收益率最极端（top/bottom pct）的样本，
    平均提升 ML 模型 IC +0.027。

3. ``str_factor_feature``
    STR (Salience Theory) 凸显性因子。行为金融学因子，均值 IC≈+0.356。
    作为 ML 输入特征（非 alpha 信号）。
"""

from analysis_v2.ml.primitives.extreme_label_builder import ExtremeLabelBuilder
from analysis_v2.ml.primitives.kalman_preprocessor import KalmanPreprocessor
from analysis_v2.ml.primitives.str_factor_feature import STRFactorFeature

__all__ = [
    "ExtremeLabelBuilder",
    "KalmanPreprocessor",
    "STRFactorFeature",
]
