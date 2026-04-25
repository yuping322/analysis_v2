"""中性化因子 — 已废弃

截面中性化现在由 FactorPipeline 统一处理，不再作为独立因子类存在。

使用方式:
    # 在 FactorPipeline 中统一处理
    from analysis_v2.factors.pipeline import FactorPipeline, PostProcessStep
    
    pipeline = FactorPipeline()
    result = pipeline.run(
        factors=["pe_ratio", "pb_ratio"],
        symbols=["000001.SZ", "000002.SZ"],
        end_date="2024-01-30",
        postprocess=[
            PostProcessStep("winsorize"),
            PostProcessStep("neutralize"),  # 截面中性化
            PostProcessStep("standardize", winsorize_first=False),
        ],
    )

保留此文件是为了兼容旧导入，NeutralizedFactor 已移除。
"""

import warnings

warnings.warn(
    "neutral.py 已废弃。截面中性化由 FactorPipeline 统一处理，"
    "请使用 factors.pipeline.PostProcessStep('neutralize')",
    DeprecationWarning,
    stacklevel=2,
)

# 兼容: 旧代码可能从 neutral 导入 FactorRegistry，保持可用
from .base import FactorRegistry

__all__ = ["FactorRegistry"]
