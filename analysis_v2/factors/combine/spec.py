"""CombineSpec —— 给策略层之外的调用方用的轻量合成规格。

算子只读五样东西（实测：``getattr(spec, ...)`` 在 ops.py 里共 23 处，
字段只有这五个）：

    directional_weights / weights   因子名 → 权重（前者带方向，优先）
    negate_factors                  需要取负的因子名集合
    standardize                     "raw" / "zscore" / "rank_pct"
    weight_compose                  op / window / min_periods / clip_ic

``StrategyMeta`` 天然满足这组属性，所以策略层直接把它传进算子即可
（这也是 107 个存量调用点不用改的原因）。本类是给 ``factors`` /
``backtesting`` / ``ml`` 这些不认识 ``StrategyMeta`` 的调用方用的。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class WeightComposeSpec:
    """算法名 + 算法参数。

    与 ``strategies/config.py::WeightComposeSpec`` 字段同名同义——策略层那份
    保留（它还承担 ``parse()`` 的字符串协议与注册表校验），本类是层无关的
    最小版本。
    """

    op: str = "equal"
    window: int = 60
    min_periods: int = 20
    clip_ic: float = 0.05


@dataclass(frozen=True)
class CombineSpec:
    """一次因子合成的完整描述。"""

    directional_weights: Mapping[str, float] | None = None
    weights: Mapping[str, float] | None = None
    negate_factors: Sequence[str] = ()
    standardize: str = "raw"
    weight_compose: WeightComposeSpec = field(default_factory=WeightComposeSpec)
    #: 算子专属参数（corr_penalized 的 gamma、cap_weights 的 cap 等）。
    #: 收进这里之后一个 CombineSpec 就能完整描述一次合成——在此之前它们只能
    #: 通过 ``Strategy.generate(**kwargs)`` 传，没有契约、不能序列化、
    #: 不能进参数扫描。
    extra: Mapping[str, Any] = field(default_factory=dict)


__all__ = ["CombineSpec", "WeightComposeSpec"]
