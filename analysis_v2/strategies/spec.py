"""StrategySpec —— 策略的声明式形态：alpha + 个股 + 参数（ADR-0014 §S2）。

**为什么要这套东西**：`protocol.py::generate()` 把三件事焊在一个函数里——
打分、选股、配权（`protocol.py` 里那行 `_row_topk_equal_weights(composite,
meta.top_k)` 就是写死的"等权买前 k 只"）。三个后果：

1. 算子专属参数只能走 ``**kwargs``，没有契约、不能序列化、不能进参数扫描；
2. 想单独验证"打分对不对"必须跑完整回测；
3. 换配权方式要改 `generate()` 本身。

拆成四个 frozen dataclass 之后，一条策略就是一份可落 YAML、可进参数扫描、
可溯源的配置。

**与 StrategyMeta 的关系**：并存。`StrategyMeta` 有 107 个存量调用点，
本模块提供 :func:`from_meta` 做单向转换，存量策略逐个迁移，全部迁完再删
`StrategyMeta`——不设时限，见
``docs/plans/single_strategy_execution_plan_20260901.md`` §4.4。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from analysis_v2.backtesting.cost_model import DEFAULT_COSTS, TradingCosts
from analysis_v2.factors.combine.spec import CombineSpec, WeightComposeSpec

if TYPE_CHECKING:
    from collections.abc import Mapping

# ═══════════════════════════════════════════════════════════════════════════
# 第 1 段：打分
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class LabelSpec:
    """模型口径合成要预测什么。"""

    #: "forward_return" / "forward_rank"
    kind: str = "forward_return"
    horizon: int = 5


@dataclass(frozen=True)
class TrainSpec:
    """滚动训练配置。

    **硬约束**：模型口径的合成必须走滚动训练。用全样本训练出的模型去回测，
    样本内夏普可以刷到任意高，数字没有意义。
    """

    lookback: int = 750
    retrain_every: int = 20
    min_train_size: int = 250


@dataclass(frozen=True)
class ModelSpec:
    """训练出来的合成器 —— 与 ``CombineSpec`` 处在同一位置的另一种取值。

    公式合成（``CombineSpec``）与模型合成（本类）是"把 N 个因子变成一个分数"
    这一步的两种实现，不是两条路。放同一个字段才能在同一张参数扫描表里
    直接比较——同样的因子集、同样的选股规则、同样的成本，只换合成方式。
    """

    kind: str = "lightgbm"  # lightgbm / xgboost / torch_mlp / torch_gru
    label: LabelSpec = field(default_factory=LabelSpec)
    train: TrainSpec = field(default_factory=TrainSpec)
    params: Mapping[str, Any] = field(default_factory=dict)
    #: 已训练模型的路径；None = 按 ``train`` 现场滚动训练
    artifact: str | None = None


@dataclass(frozen=True)
class AlphaSpec:
    """打分模型：哪些因子、怎么合成。"""

    name: str
    #: 因子名 → 先验权重/方向。用 Mapping 而不是 tuple，是因为方向是因子的
    #: 固有属性（等权也要能写 -1.0）——用 tuple 就得再开一个 directions 字段，
    #: 那正是 StrategyMeta 同时有 weights 和 directional_weights 的毛病。
    factors: Mapping[str, float] = field(default_factory=dict)
    #: 公式合成 或 模型合成
    combine: CombineSpec | ModelSpec = field(default_factory=CombineSpec)
    standardize: str = "zscore"
    #: ("industry", "size") 之类
    neutralize: tuple[str, ...] = ()

    @property
    def is_model_based(self) -> bool:
        return isinstance(self.combine, ModelSpec)

    @property
    def is_in_sample(self) -> bool:
        """这套配置算出的分数是否用了全样本信息。

        参数扫描的结果表必须把这一列标出来，否则会拿样本内的数去和样本外的
        比。``ic_weighted`` / ``ir_weighted`` 的 docstring 自己写明是
        IN-SAMPLE（``factors/combine/ops.py``）；模型口径若没有 ``train``
        配置同理。
        """
        if isinstance(self.combine, ModelSpec):
            return self.combine.artifact is not None
        return self.combine.weight_compose.op in {"ic_weighted", "ir_weighted"}


# ═══════════════════════════════════════════════════════════════════════════
# 第 2 段：个股（选股 + 配权）
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class SelectionSpec:
    """从分数表到权重表。"""

    #: all / csi300 / csi500 / csi1000 / top{N}
    universe: str = "all"
    exclude: tuple[str, ...] = ("st", "suspended", "new_listing")
    top_k: int = 30
    #: 当前唯一实现是 "equal"。**这是将来接约束求解的插座**——加一个
    #: "optimized" 实现即可，AlphaSpec / SelectionSpec / RunSpec 的签名一个字
    #: 不改。本期不实现它（ADR-0014 把组合优化列为范围外），但位置留出来。
    weighting: str = "equal"
    rebalance_days: int = 5


# ═══════════════════════════════════════════════════════════════════════════
# 第 3 段：执行与成本
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class RunSpec:
    """执行口径。收益/成本/指标一律走 ``execute_weights``（ADR-0005）。"""

    start: str | None = None
    end: str | None = None
    costs: TradingCosts = DEFAULT_COSTS
    execution_lag: int = 1
    benchmark: str | None = None
    initial_capital: float = 1_000_000.0


# ═══════════════════════════════════════════════════════════════════════════
# 合起来
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class StrategySpec:
    """一条策略的完整声明。"""

    name: str
    alpha: AlphaSpec
    selection: SelectionSpec = field(default_factory=SelectionSpec)
    run: RunSpec = field(default_factory=RunSpec)

    def with_params(self, **overrides: Any) -> StrategySpec:
        """按 ``段.字段=值`` 覆盖参数，返回新实例（参数扫描用）。

        ``spec.with_params(**{"alpha.combine.window": 60, "selection.top_k": 20})``
        """
        import dataclasses

        alpha, selection, run = self.alpha, self.selection, self.run
        for path, value in overrides.items():
            head, _, rest = path.partition(".")
            if not rest:
                msg = f"参数路径要写成 '段.字段'，收到 {path!r}"
                raise ValueError(msg)
            if head == "alpha":
                alpha = _nested_replace(alpha, rest, value)
            elif head == "selection":
                selection = dataclasses.replace(selection, **{rest: value})
            elif head == "run":
                run = dataclasses.replace(run, **{rest: value})
            else:
                msg = f"未知的段 {head!r}；应为 alpha / selection / run"
                raise ValueError(msg)
        return StrategySpec(name=self.name, alpha=alpha, selection=selection, run=run)


def _nested_replace(obj: Any, path: str, value: Any) -> Any:
    """``dataclasses.replace`` 的嵌套版：``"combine.window"`` → 逐层替换。"""
    import dataclasses

    head, _, rest = path.partition(".")
    if not rest:
        return dataclasses.replace(obj, **{head: value})
    child = getattr(obj, head)
    return dataclasses.replace(obj, **{head: _nested_replace(child, rest, value)})


# ═══════════════════════════════════════════════════════════════════════════
# StrategyMeta → StrategySpec（单向，字段是子集关系）
# ═══════════════════════════════════════════════════════════════════════════


def from_meta(meta: Any) -> StrategySpec:
    """把存量 ``StrategyMeta`` 机械映射成 ``StrategySpec``。

    单向转换：``StrategySpec`` 的字段是 ``StrategyMeta`` 的子集加上分段结构，
    反向转换没有意义（``StrategyMeta`` 还带着一堆覆盖层配置）。
    """
    wc = getattr(meta, "weight_compose", None)
    combine = CombineSpec(
        directional_weights=dict(getattr(meta, "directional_weights", None) or {})
        or None,
        weights=dict(getattr(meta, "weights", None) or {}) or None,
        negate_factors=tuple(getattr(meta, "negate_factors", None) or ()),
        standardize=getattr(meta, "standardize", "raw"),
        weight_compose=WeightComposeSpec(
            op=getattr(wc, "op", "equal"),
            window=int(getattr(wc, "window", 60)),
            min_periods=int(getattr(wc, "min_periods", 20)),
            clip_ic=float(getattr(wc, "clip_ic", 0.05)),
        ),
    )
    factors: Mapping[str, float] = dict(
        getattr(meta, "directional_weights", None) or {}
    ) or dict(getattr(meta, "weights", None) or {})
    return StrategySpec(
        name=meta.name,
        alpha=AlphaSpec(
            name=meta.name,
            factors=factors,
            combine=combine,
            standardize=getattr(meta, "standardize", "raw"),
        ),
        selection=SelectionSpec(
            top_k=int(getattr(meta, "top_k", 30)),
            rebalance_days=int(getattr(meta, "rebalance_days", 5)),
        ),
    )


__all__ = [
    "AlphaSpec",
    "LabelSpec",
    "ModelSpec",
    "RunSpec",
    "SelectionSpec",
    "StrategySpec",
    "TrainSpec",
    "from_meta",
]
