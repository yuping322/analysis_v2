"""evaluation.unified — 统一因子评估接口

包装 evaluation/statistics/ 下的现有实现，提供一致的调用签名。

用法:
    from analysis_v2.evaluation.unified import FactorEval

    eval = FactorEval()
    ic_df = eval.ic(factor_panel, returns_panel)
    ir_df = eval.ir(ic_series)
    quality = eval.quality(factor_panel)
"""

from __future__ import annotations

from .evaluator import FactorEval

__all__ = ["FactorEval"]
