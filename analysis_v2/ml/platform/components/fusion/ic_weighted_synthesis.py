"""IC/IR 加权合成组件 — 按 IC/IR 时序给因子分配动态权重。

融合层(L3)改进：从"等权投票"改成"按历史表现加权"。

对比：
  - 等权 = 民主投票
  - IC加权 = 按过去60d的IC均值加权（收益导向）
  - IR加权 = 按信息比率加权（稳定性导向）
  - RollingIC加权 = 动态调整（自适应市场）

与 C7_Adaptive_IC 的区别：
  C7_Adaptive_IC 是策略层实现；本组件是通用 Component，
  可注入到任意 pipeline 中。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.core.component import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
)
from analysis_v2.ml.platform.components.fusion.weighted_combiners import (
    ICWeightedCombiner,
    IRWeightedCombiner,
    RollingICWeightedCombiner,
)


class ICWeightedSynthesisComponent(ComponentBase):
    """用信号日前 expanding IC 均值做权重，合成单一 alpha 信号。

    权重可负（IC为负的因子被反向）。
    """

    meta = ComponentMeta(
        name="ic_weighted_synthesis",
        category="fusion.synthesis",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel"),
        description="IC加权 alpha 合成 — 因果 expanding IC 均值",
    )

    def __init__(self, output_name: str = "alpha"):
        self.output_name = output_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        return ICWeightedCombiner(output_name=self.output_name)(ctx)


class RollingICWeightedSynthesisComponent(ComponentBase):
    """用信号日前 trailing 60d IC 动态加权，合成单一 alpha 信号。

    与 C7_Adaptive_IC 思路相同，但作为通用 Component 注入。
    """

    meta = ComponentMeta(
        name="rolling_ic_weighted_synthesis",
        category="fusion.synthesis",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel"),
        description="滚动 60d IC 加权 alpha 合成 — 动态适应市场",
    )

    def __init__(
        self,
        window: int = 60,
        min_periods: int = 20,
        output_name: str = "alpha",
    ):
        self.window = window
        self.min_periods = min_periods
        self.output_name = output_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        return RollingICWeightedCombiner(
            output_name=self.output_name,
            window=self.window,
            min_periods=self.min_periods,
        )(ctx)


class IRWeightedSynthesisComponent(ComponentBase):
    """用信号日前 IC/IC_std 做权重（稳定性优先）。

    IR = mean(IC) / std(IC)，IR高的因子获得更高权重。
    """

    meta = ComponentMeta(
        name="ir_weighted_synthesis",
        category="fusion.synthesis",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel"),
        description="IR加权 alpha 合成 — 因果 IC均值/标准差",
    )

    def __init__(self, output_name: str = "alpha"):
        self.output_name = output_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        return IRWeightedCombiner(output_name=self.output_name)(ctx)


__all__ = [
    "ICWeightedSynthesisComponent",
    "IRWeightedSynthesisComponent",
    "RollingICWeightedSynthesisComponent",
]
