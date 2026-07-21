# I2：`_runtime/weight/compose.py` 与 `ml/platform` fusion 接口契约

> 改进对象：v1 主方案 §「P0 → 新建 `_runtime/` → `compose.py`」/ §「风险与回退」中关于"不重写算法"的说明。
> 状态：草案，2026-07-14 基线。
> 影响阶段：P0 起整个 M1 + P0/P1/P2 中所有 `weight_compose != ""` 的策略。

## 问题陈述

v1 文档说 `_runtime/weight/compose.py` 「复用 `ml/platform/components/fusion/ic_weighted_synthesis.py` / `weighted_combiners.py` / `portfolio_combiners.py`，**不重写算法**，只做 framework 接入」。

实测两边接口**形态完全不同**，"不写适配层"是错的：

| 维度 | `WeightedCompositeStrategy.generate` (strategies/protocol.py:124) | `ICWeightedCombiner.__call__` (fusion/weighted_combiners.py:131) |
|---|---|---|
| 输入形态 | `factor_panels: dict[str, DataFrame(date×symbol)]` | `ctx: Context`，需 `ctx.panel("factor_panel")` |
| 输入形态（factor） | 每因子一份独立 DataFrame | 一份 MultiIndex DataFrame，columns=factor_names |
| Returns 输入 | `close_panel` 仅用于对齐 | `ctx.panel("returns_panel")` 或 `close.pct_change(-1).shift(-1)` |
| 输出形态 | `DataFrame(date×symbol)` 权重矩阵 | `DataFrame(date×symbol, columns=[output_name])` alpha 单列 |
| 选股阶段 | `_row_topk_equal_weights` 在末尾做 | 不做，输出是连续 alpha 值，由下游 selector 处理 |
| 生命周期 | 无 ctx，无 Lifecycle | ComponentBase + Lifecycle.EXPERIMENTAL |

直接 import 等于：要么把 `WeightedCompositeStrategy.generate` 改成构建 `Context` 再调 combiner（破坏其他用法），要么让 combiner 暴露非 ctx 入口（破坏 fusion 模块化边界）。**两条都不该走**。

## 设计目标

- **明确接口契约**：`_runtime/weight/compose.py` 是壳化层与 fusion 层之间的**适配层**，**不是 fusion 层的薄包装**。
- **不渗透 fusion 的 Context/Lifecycle**：壳化层不感知 Platform 上下文。
- **不做隐式转换**：`factor_panels: dict` ↔ `factor_panel: MultiIndex` 的转换是显式函数，可独立单元测试。
- **算子注册表独立**：`_runtime/registry.py` 的算子表与 fusion 模块的 ComponentMeta 注册表分离，避免 lifecycle 串扰。
- **可单测**：每个 compose 算子不依赖 `Context`，只接受 `(factor_panels: dict, returns_panel: DataFrame, close_panel: DataFrame, meta: StrategyMeta) -> DataFrame`。

## 接口契约

### `_runtime/weight/compose.py` 函数签名

```python
from typing import Protocol, Callable
import pandas as pd
from analysis_v2.strategies.config import StrategyMeta


class ComposeOp(Protocol):
    """compose 算子协议。
    
    Args:
        factor_panels: {factor_name: DataFrame(date×symbol)}.
        returns_panel: DataFrame(date×symbol) of forward returns, nullable for
            ops that don't need IC, e.g. risk_parity 只需 close.
        close_panel: DataFrame(date×symbol), always available.
        meta: StrategyMeta, contains directional_weights / weight_compose params.
        kwargs: 算子特定参数，从 meta.config 取出注入。
    
    Returns:
        DataFrame(date×symbol), composite score (NOT weights).
        下游 _row_topk_equal_weights 负责转权重。
    
    NOTE:
        - 不返回权重矩阵；选股是壳化层统一做。
        - 不修改 factor_panels；调用方负责不可变性。
        - 必须可重入，无状态。
    """
    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: StrategyMeta,
        **kwargs: Any,
    ) -> pd.DataFrame: ...


# 注册表
_COMPOSE_OPS: dict[str, ComposeOp] = {}


def register_compose(name: str) -> Callable[[type], type]:
    def deco(cls):
        if not hasattr(cls, "__call__") with ComposeOp signature:
            raise TypeError(f"{cls.__name__} 不符合 ComposeOp 协议")
        _COMPOSE_OPS[name] = cls()
        return cls
    return deco


def get_compose_op(name: str) -> ComposeOp:
    if ":" in name:  # "rolling_ic:60d" 解析
        base, params = name.split(":", 1)
        op = _COMPOSE_OPS.get(base)
        if op is None:
            raise KeyError(f"weight_compose='{name}' 未注册")
        return _ParamWrapper(op, params)
    if name not in _COMPOSE_OPS:
        raise KeyError(f"weight_compose='{name}' 未注册；已知: {list(_COMPOSE_OPS)}")
    return _COMPOSE_OPS[name]
```

### `WeightedCompositeStrategy.generate` 改造后分支

```python
def generate(self, factor_panels, close_panel, **kwargs):
    if self._meta.directional_weights or self._meta.weight_compose:
        return self._generate_via_compose(factor_panels, close_panel, **kwargs)
    return self._generate_legacy_rank_pct(factor_panels, close_panel, **kwargs)

def _generate_via_compose(self, factor_panels, close_panel, **kwargs):
    returns_panel = kwargs.pop("returns_panel",
                                close_panel.pct_change(fill_method=None).shift(-1))
    op = _runtime.get_compose_op(self._meta.weight_compose or "equal")
    composite = op(factor_panels, returns_panel, close_panel, self._meta,
                   **self._meta.config.get("compose_kwargs", {}))
    weights_df = _row_topk_equal_weights(composite, self._meta.top_k)
    return weights_df.reindex(...).fillna(0.0)
```

> `weight_compose=""` 时降级到 legacy `rank_pct` 路径，对 107 个现有 `StrategyMeta` 实例化零影响。

### fusion 适配层（独立模块）

```python
# analysis_v2/strategies/_runtime/weight/_fusion_adapter.py
"""fusion 算子适配层：把 fusion/ICWeightedCombiner 等组件适配为 ComposeOp 协议。"""

import pandas as pd
from analysis_v2.ml.platform.components.fusion.weighted_combiners import (
    ICWeightedCombiner, IRWeightedCombiner, RollingICWeightedCombiner,
)
from analysis_v2.ml.platform.components.fusion.portfolio_combiners import (
    RiskParityCombiner, InverseVolCombiner,
)


def _panels_to_multiindex(factor_panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """{factor_name: date×symbol} -> date×symbol MultiIndex DataFrame, columns=factor_names."""
    stacked = pd.concat({k: v.stack() for k, v in factor_panels.items()}, axis=1)
    stacked.columns = list(factor_panels.keys())
    return stacked  # index=(date, symbol), columns=factor names


def _call_fusion_combiner(
    combiner_cls, factor_panels, returns_panel, close_panel, **kwargs
) -> pd.DataFrame:
    """fusion combiner 调用 + 输出 unstack 回 date×symbol。
    
    NOTE: 不构建完整 Platform Context; 只取 combiner 的算法核心。
    """
    factor_panel = _panels_to_multiindex(factor_panels)
    # 看 combiner 是不是直接接受 (factor_panel, returns_panel) 而非 ctx
    # 必要时复制 combiner.__call__ 算法核心，但保留原 fusion 实现做对照测试
    ...
    return composite_date_x_symbol
```

> 关键决策：**`_call_fusion_combiner` 不实例化 ctx**，而是把 combiner 类的算法核心拆出复用（fusion 模块如果改了，adapter 提供的算术核心单元测试会先抓到差量）。

### 算子清单（P0 落地范围）

| 算子 name | 算法来源 | 是否需要 returns | 备注 |
|---|---|---|---|
| `equal` | 直接 `Σ w · factor[panel]` | 否 | 降级默认路径 |
| `ic_weighted` | fusion `ICWeightedCombiner` | 是 | 全期 IC 均值权重 |
| `ir_weighted` | fusion `IRWeightedCombiner` | 是 | IC/std 权重 |
| `rolling_ic:Nd` | fusion `RollingICWeightedCombiner` | 是 | N 日窗口 IC |
| `risk_parity` | fusion `RiskParityCombiner` | 否（用 close波动率） | 风险平价 |
| `inverse_vol` | fusion `InverseVolCombiner` | 否 | 反波动率 |

不在 P0 落地：`leodait_wolf_min_var` / `extreme_trainer` —— P3 addendum 评估。

## 接口契约单元测试

`tests/strategies/test_compose_op_contract.py`：

```python
import pytest
import pandas as pd
from analysis_v2.strategies._runtime.weight.compose import get_compose_op

@pytest.mark.parametrize("op_name", ["equal", "ic_weighted", "ir_weighted",
                                      "rolling_ic:60d", "risk_parity", "inverse_vol"])
def test_compose_op_contract(op_name, sample_factor_panels, sample_returns_panel,
                              sample_close_panel, sample_meta):
    op = get_compose_op(op_name)
    
    # 1. 可重入：连续 2 次调用结果完全相同
    out1 = op(sample_factor_panels, sample_returns_panel, sample_close_panel, sample_meta)
    out2 = op(sample_factor_panels, sample_returns_panel, sample_close_panel, sample_meta)
    pd.testing.assert_frame_equal(out1, out2)
    
    # 2. 输出 shape: date×symbol
    assert out1.shape == sample_close_panel.shape
    
    # 3. 无副作用：factor_panels 未被修改
    for k, v in sample_factor_panels.items():
        assert v.equals(sample_factor_panels[k])
    
    # 4. 不依赖 close 之外的隐藏状态
    op_stateless = get_compose_op(op_name)
    out3 = op_stateless(sample_factor_panels, sample_returns_panel,
                        sample_close_panel.copy(deep=True), sample_meta)
    pd.testing.assert_frame_equal(out1, out3)
```

## fusion 算法核心抽取策略

对每个 fusion combiner：

> **v2 修订（明文承认 fork）**：
> v1 草稿"拷贝算法核心函数"实际是**完整 fork** fusion 模块的算法实现到 `_runtime/weight/compose.py`。
> 不存在"共享算法核心"——`WeightedCompositeStrategy.generate` 与 `ICWeightedCombiner.__call__`
> 是两个独立代码路径，只是数学公式一致。
>
> 由此带来的代价（v2 明文承认）：
> 1. **双份维护**：fusion 内部算法优化时（如 `numpy.partition` 替代 merge sort），
>    `_runtime` 这边不会自动跟上；需要手动 port。
> 2. **CI 对照测试 = drift detector**：当 fusion 修改时，对照测试会 fail，**这是预期行为**，
>    不算回归；处理流程是 rebase `_runtime` 端。
> 3. **未来 fusion 暴露 ctx-less 入口**（`alpha_lab_platform_merge.md` 修）后，
>    `_runtime` 可以改为 import 复用；但在那之前，**独立实现是工程上的正确选择**。

1. **实现等价算法**到 `_runtime/weight/compose.py`（不 import fusion 类；与 fusion 公式对齐而非代码共享）。
2. **同时保留 fusion 类原版**。
3. **每 P0 commit 加一组对照测试**（drift detector，不是 regression gate）：

```python
def test_compose_matches_fusion_ic_weighted_formula():
    """drift detector: fusion 与 _runtime 端 IC 计算公式一致.

    NOTE: 这是 drift detector，不是 shell 等价性测试。
    fusion 改算法时这里会 fail（预期），处理流程是 rebase _runtime 端。
    shell 等价性用 I1 矩阵的 `dynamic_weight_fn 实现替换` 档 (IC < 0.005, Sharpe < 0.05)。
    """
    from analysis_v2.ml.platform.components.fusion.weighted_combiners import ICWeightedCombiner
    from analysis_v2.strategies._runtime.weight.compose import ic_weighted_compose

    fusion_result = _call_fusion_via_test_harness(ICWeightedCombiner, ...)
    runtime_result = ic_weighted_compose(...)

    np.testing.assert_allclose(fusion_result, runtime_result, atol=1e-6)
    # 用 assert_allclose 而非 assert_frame_equal：
    # 1e-10 锁 fusion vs runtime 端会因 fp noise 误报；1e-6 容忍 sum-order 差异。
```

> **drift detector 行为约定**：
> - fail 时不阻止 PR merge；发 warning + Slack 通知 fusion 维护人 + _runtime 维护人
> - 维护人协商 rebase 计划（"fusion→_runtime 同步"或"_runtime→fusion 同步"）
> - 同步后更新本测试基线（不是更新 shell 的 baseline.parquet——那是 I1 的事）

## 风险与缓解

| 风险 | 缓解 |
|---|---|
| Fork fusion 算法 = 双份维护（v2 承认） | drift detector 监控 fusion 升级；rebase `_runtime` 端是手工流程（见上节） |
| `risk_parity` 需要 close 波动率而非 returns | ComposeOp 协议明确 `returns_panel: None` 合法；算子内部决定要不要算 |
| `rolling_ic:Nd` 参数解析格式未知 | `_ParamWrapper` 白名单 `"rolling_ic"` 支持冒号；其他算子拒绝参数 |
| `_call_fusion_combiner` 内部用 `pct_change(-1).shift(-1)` 算 returns 与 fusion 原版定义不一致 | adapter 单测锁定 fusion 原版算 returns 的方式，强制一致 |
| fusion `ComponentBase` 引入副作用（例如 self.history 缓存） | `_runtime` 不实例化 fusion 类，只 import 算法函数（v2 修订） |

> **v2 修订（`_call_fusion_combiner` 设计）**：
> v1 草稿写"不构建完整 Platform Context；只取 combiner 的算法核心"——这是**自相矛盾**：
> 既然"不构建 Context"，就无法"取"一个 ctx-only 方法的算法核心。
> 实际可行的两种实现：
> 1. **完整 fork**（v2 选这条）：`_runtime/weight/compose.py` 独立实现 6 个算子，
>    `fusion/weighted_combiners.py` 不被 import；测试用 drift detector 监控分叉
> 2. **build minimal Context**：fusion 暴露 `ICWeightedCombiner.compute(panel, returns, **kwargs)` 
>    作为 ctx-less 入口，`_runtime` 包一层；需要 fusion 模块化边界松动
> v1 草稿"两条都不该走"+ "scoop 算法核心"是 **第 3 种不可能的设计**。
> v2 明文选 #1，理由是 AGENTS.md "Simplicity First" + 维护成本与 shell 等价性需求是匹配的
> （shell 不需要 fusion 的内部优化，drift 风险用 detector 控制）。

## 不接受的方案

- ❌ 让 `WeightedCompositeStrategy` 接受 `Context` 参数 — 破坏 107 个 `StrategyMeta` 调用路径。
- ❌ 让 fusion 暴露 non-ctx 入口 — fusion 模块化边界由 alpha_lab_platform_merge.md 锁定，不能为壳化破坏。
- ❌ 让 `_runtime/weight/compose.py` 走 `Context.from_panels(...)` 临时建 ctx — 引入隐藏 lifecycle，难单测。

## 阶段验收

- P0 commit 1 落 `_runtime/weight/compose.py` 骨架 + `equal` 算子 + 单测 → 5 算子各自一个 commit（P0 commit 2-6 分别）。
- 每个 commit 必须同时包含对应 fusion 对照测试。
- M1 完成定义：6 算子全部注册，对照测试全绿。
