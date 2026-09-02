"""factors/combine —— 因子合成的唯一家（ADR-0014 硬规则 2）。

"把 N 个因子揉成一个分数"这件事，全仓库只在这里实现。任何新增合成算法只能
注册进本包的 registry，不得在 ``strategies/`` / ``backtesting/`` / ``ml/``
内另起实现（``tests/test_architecture.py`` 强制）。

历史：这套数学原本散在 6 个地方（strategies/_runtime/weight/compose.py、
backtesting/strategy_compose.py、backtesting/multi_factor.py、
ml/platform/components/fusion/、factors/cross_section_ops.py、
evaluation/statistics/composite/builder.py），其中前者与 ml fusion 是
**有意的 fork**，还配了个"漂移失败不阻塞 PR"的检测器。见
``docs/design/single_strategy_consolidation_design_20260901.md`` §1。

**收敛的是算法库，不是调用点的行为**：各处的默认标准化口径与 IC 口径本就
不同（黄金快照里 ``compose_factors::equal_weight`` 与
``strategies_compose::equal`` 的 sum_sq 分别是 1741.46 与 1951.03），
强行统一就是偷偷改数值。所以每种变体在这里注册成**独立算子**，
老调用点按名字选到自己那一个，数值逐值不变。

用法::

    from analysis_v2.factors.combine import combine, CombineSpec, WeightComposeSpec

    score = combine(
        panels,                                   # {因子名: date×symbol}
        spec=CombineSpec(
            directional_weights={"mom": 1.0, "rev": -1.0},
            standardize="zscore",
            weight_compose=WeightComposeSpec(op="rolling_ic", window=60),
        ),
        returns=returns_panel,                    # IC 族必需
        close=close_panel,                        # vol 族必需
    )
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from analysis_v2.factors.combine import ops as _ops
from analysis_v2.factors.combine.registry import (
    CombineOp,
    CombineOpRegistry,
    register_combine,
)
from analysis_v2.factors.combine.spec import CombineSpec, WeightComposeSpec
from analysis_v2.factors.combine.standardize import apply_standardize

resolve_op = _ops.resolve_combine_op


def list_ops() -> list[str]:
    """已注册的合成算子名。"""
    return CombineOpRegistry.list()


def combine(
    panels: Mapping[str, pd.DataFrame],
    *,
    spec: CombineSpec | Any,
    returns: pd.DataFrame | None = None,
    close: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """把多个因子面板合成一张分数表（date × symbol）。

    Args:
        panels: ``{因子名: DataFrame(date × symbol)}``。
        spec: 任何具备 ``directional_weights`` / ``weights`` /
            ``negate_factors`` / ``standardize`` / ``weight_compose`` 属性的
            对象——``CombineSpec`` 或策略层的 ``StrategyMeta`` 都可以。
        returns: 前向收益面板，IC 族算子（ic_weighted / ir_weighted /
            rolling_ic / corr_penalized）必需。
        close: 收盘价面板，vol 族算子（risk_parity / inverse_vol）必需；
            其余算子只用它对齐索引。
        **kwargs: 透传给算子的额外参数。``spec.extra`` 里的项会先铺进来，
            显式 kwargs 优先。

    Returns:
        DataFrame(date × symbol) 的合成**分数**（不是权重）。
    """
    op = resolve_op(spec.weight_compose.op)
    if close is None:
        close = next(iter(panels.values())) if panels else pd.DataFrame()
    merged: dict[str, Any] = dict(getattr(spec, "extra", None) or {})
    merged.update(kwargs)
    return op(dict(panels), returns, close, spec, **merged)


__all__ = [
    "CombineOp",
    "CombineOpRegistry",
    "CombineSpec",
    "WeightComposeSpec",
    "apply_standardize",
    "combine",
    "list_ops",
    "register_combine",
    "resolve_op",
]
