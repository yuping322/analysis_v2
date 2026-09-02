"""ComposeOp 薄壳 —— 算法体已下沉到 ``factors/combine/ops.py``（ADR-0014）。

本模块 2026-09-01 起不含任何合成数学，只做转发。策略层的 107 个存量调用点
（``protocol.py`` / ``compiler.py`` / ``conditional/dispatch.py`` /
``production`` / ``regime`` 等）继续 import 这里的名字，签名与数值都不变——
算子读的那五个字段（directional_weights / weights / negate_factors /
standardize / weight_compose）``StrategyMeta`` 天然具备，所以 ``StrategyMeta``
可以原样传进新算子。

为什么要下沉：原协议第四个参数是 ``StrategyMeta``（Layer 2.5 的数据类），
算子一旦要求它就永远下不到 Layer 1，于是别处要用只能重抄一份——仓库里因此
长出了 6 份因子合成实现，其中与 ``ml/platform/components/fusion/`` 那份是
**有意的 fork**，还配了个"漂移失败不阻塞 PR"的检测器。见
``docs/design/single_strategy_consolidation_design_20260901.md`` §1。

新代码请直接用 ``analysis_v2.factors.combine``。
"""

from __future__ import annotations

from analysis_v2.factors.combine.ops import (
    _CapWeightsRegistryEntry,
    _CorrPenalizedCompose,
    _EqualCompose,
    _ICWeightedCompose,
    _InverseVolCompose,
    _IRWeightedCompose,
    _ParamWrapper,
    _ReturnDrawdownRatioCompose,
    _RiskParityCompose,
    _RollingICCompose,
    cap_weight_vector,
    cap_weights,
    compute_corr_penalized_weights,
    compute_return_drawdown_weights,
)
from analysis_v2.factors.combine.ops import (
    resolve_combine_op as resolve_compose_op,
)
from analysis_v2.factors.combine.standardize import apply_standardize
from analysis_v2.strategies._runtime.weight.decay_gate import (
    _decay_tier,
    compute_decay_multipliers,
    decay_gated,
    decay_gated_compose,
)

#: 兼容旧调用点：`_fusion_adapter.py` 与若干测试按名字取算子实例。
equal_compose = _EqualCompose()
ic_weighted_compose = _ICWeightedCompose()
ir_weighted_compose = _IRWeightedCompose()
rolling_ic_compose = _RollingICCompose()
risk_parity_compose = _RiskParityCompose()
inverse_vol_compose = _InverseVolCompose()
corr_penalized_compose = _CorrPenalizedCompose()
return_drawdown_ratio_compose = _ReturnDrawdownRatioCompose()
cap_weights_compose = _CapWeightsRegistryEntry()

__all__ = [
    "_ParamWrapper",
    "_decay_tier",
    "apply_standardize",
    "cap_weight_vector",
    "cap_weights",
    "cap_weights_compose",
    "compute_corr_penalized_weights",
    "compute_decay_multipliers",
    "compute_return_drawdown_weights",
    "corr_penalized_compose",
    "decay_gated",
    "decay_gated_compose",
    "equal_compose",
    "ic_weighted_compose",
    "inverse_vol_compose",
    "ir_weighted_compose",
    "resolve_compose_op",
    "return_drawdown_ratio_compose",
    "risk_parity_compose",
    "rolling_ic_compose",
]
