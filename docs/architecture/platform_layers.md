# ML Platform — 分层契约

## 依赖方向（单向：上 → 下）

```
Layer 2: 编排层 (pipeline/) — ComponentBase, PipelineBuilder, Context (三明治模式)
    ↑ reads/writes
Layer 1: 纯函数层 (evaluators/) — evaluate_factor(), run_anti_overfit(), compute_period_stats()
    ↑ calls
Layer 0: 基础设施层 (core/) — core.ic_core, primitives/
```

## 契约规则

### Layer 1 (evaluators/) — 纯函数

- **不 import**: Context, ComponentBase, ComponentMeta, PipelineBuilder, registry
- **不依赖**: analysis_v2.ml.platform.protocols.*, analysis_v2.ml.platform.pipeline.*
- **入参**: pandas DataFrames/Series + 标量参数
- **出参**: dataclass / plain dict / scalar
- **允许 import**: core.ic_core, numpy, pandas, scipy, evaluation.statistics.*
- **可读**: evaluators.*（同层其他子模块）

### Layer 2 (pipeline/) — Component (三明治模式)

每个 Component 的 `__call__()` 遵循固定模式：
1. 读 Context — `ctx.panel(...)`
2. 调用 Layer 1 纯函数（不自己算指标）
3. 写回 Context — `return pd.DataFrame(...)`

**约束**:
- Component **不能** import `core.ic_core`、`evaluation.statistics.*` 直接算指标
- Component **不能** 自己拼 `FactorEvalResult`（返回 DataFrame 即可，Layer 1 负责拼 dataclass）
- Component 的正常逻辑 ≤60 行（有合理例外 ≤90 行）
- 生命周期由 `ComponentMeta.lifecycle` 控制（CORE → 失败抛异常，EXPERIMENTAL → 失败跳过）

### Layer 0 (core/) — 仅被 Layer 1 import

Layer 2 的 Component **只能** 通过 Layer 1 间接使用 Layer 0 的功能。

## 当前违规

| 文件 | 违规行为 | 修复状态 |
|---|---|---|
| `pipeline/alpha_lab/evaluator.py` | 直接 import `core.ic_core.cross_sectional_ic` 和 `ic_half_life` | Step 3 修复 |

## 组件目录 vs 管道目录的职责边界

| 目录 | 职责 | 使用者 |
|---|---|---|
| `components/` | 通用、可复用的平台 Component（factor_wrappers, signal_wrappers, v3_adapters） | 外部脚本、自定义管道 |
| `pipeline/alpha_lab/` | alpha_lab 管道专用的 Component（编排内部流程） | 仅被 `AlphaLabPipeline.run()` 注册 |

## 为什么不能直接 import core.ic_core

1. **绕过契约**: Component 本应只做编排，计算逻辑应集中在 Layer 1
2. **重复浪费**: `evaluate_factor()` 已经实现了全套指标，再算一遍需要维护两份代码
3. **测试盲区**: 内联计算隐藏了中间状态，无法独立测试
