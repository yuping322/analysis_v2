# 组件化策略平台改进方案

> 目标：一次做好，避免 platform 变成下一个 v5。
> 原则：**组件组合代替层级膨胀**。可拆、可测、可理解。外围功能用完即扔。

---

## 一、核心理念

### 1.1 组件化 vs 层级化

| 维度 | 当前 v2/v3/v4 | 组件模型 |
|------|--------------|---------|
| 功能复用 | 各版本复制基础设施 | 组件共享，一次做好 |
| 理解成本 | 需要理解整个版本里所有模块的耦合 | 只需要理解用到的组件及其接口 |
| 测试 | 端到端大测试，难定位 | 组件单元测试 + 场景集成测试 |
| 调试 | bug 要读完整个 pipeline | 定位到出错的组件即知 |
| 取舍 | 新想法只能往已有版本里塞 | 新想法 = 新组件，用完即弃 |
| 文档 | 架构文档跟不上代码膨胀 | 组件元数据自描述 + YAML 即文档 |

### 1.2 三档生命周期

| | CORE | EXPERIMENTAL | PERIPHERY |
|--|------|-------------|-----------|
| 角色 | 正式组件，生产可靠 | 有待验证，允许跳过 | 一次性的，用完即删 |
| 缓存 | ✅ | ✅ | ❌ |
| 出错 | 中断 pipeline | 静默跳过 | 静默跳过 |
| 测试要求 | 全部 | 全部 | 1 个基本测试 |
| 存放位置 | `components/` | `components/` | `periphery/` |
| 何时进入 | 验证通过 | 有想法但未确认 | 任何临时想法 |

---

## 二、架构

### 2.1 整体分层

```
L5  YAML 场景        scenarios/*.yaml — 组件编排即策略配置
L4  管道执行层        PipelineBuilder — 拓扑排序 DAG 执行器
L3  组件库            注册到 ComponentRegistry 的可组合模块
L2  协议层            Component / Context / Order 类型契约
L1  原语层            纯函数（sma/ema/rolling/rank/zscore 等）
L0  注册表 + 适配器    ComponentRegistry 单例 + ParquetAdapter
```

### 2.2 目录结构

```
ml/platform/
├── __init__.py          # 公开 API 导出
├── README.md            # 平台文档 / 快速开始
├── ROADMAP.md           # 差距分析与迁移进度
│
├── protocols/           # 类型契约
│   ├── component.py     # ComponentBase, ComponentMeta, Lifecycle, @component
│   ├── context.py       # Context（不可变）, PanelMeta, RegimeState
│   └── order.py         # Order, TargetPosition, Side, OrderType
│
├── registry.py          # ComponentRegistry 单例
│
├── primitives/          # 纯函数（可被任何组件和脚本 import）
│   ├── returns.py
│   ├── rolling_stats.py # rolling_mean / rolling_std / rolling_cov
│   ├── ma.py            # sma / ema / wma
│   └── percentile.py    # rolling_rank / rolling_zscore / cross_sectional_rank
│
├── pipeline/            # 管道执行
│   ├── __init__.py
│   └── builder.py       # PipelineBuilder + Step
│
├── adapters/            # 数据源适配器
│   ├── __init__.py
│   └── parquet.py       # ParquetAdapter
│
├── components/          # 永久保留的组件库（CORE + EXPERIMENTAL）
│   ├── __init__.py
│   ├── factors.py       # Alpha158, Momentum, Volatility, BarraBeta
│   ├── signals.py       # Cross / RSI / Volume / Breakout / RSRS
│   ├── v3_adapters.py   # 包装 v3 旧代码的 bridge 组件
│   ├── evaluation/      # IC/IR / TearSheet
│   ├── risk/            # 止损 / 约束
│   ├── ml/              # LabelBuilder / MLPipeline / TrainScorePipeline
│   └── decision/        # 排序 / 赋权 / 订单生成
│
├── periphery/           # PERIPHERY 组件（用完即删，不进入 git long term）
│   ├── reports/         # 报告模板
│   ├── debug/           # 调试输出
│   └── one_offs/        # 一次性分析
│
├── scenarios/           # YAML 场景配置
│   ├── __init__.py
│   ├── loader.py        # ScenarioLoader（YAML → PipelineBuilder）
│   └── *.yaml           # 各场景定义文件
│
└── bridge.py            # PipelineBacktest（→ backtesting/ 引擎）
```

### 2.3 组件分类

```
components/
├── factors.py           # 因子计算组件
│     Alpha158MA5, Alpha158MA10, Alpha158RSI, Alpha158MACD,
│     MomentumFactor, VolatilityFactor, BarraBeta, RSRSSignalFactor
│     Future: fundamental / event / alternative
│
├── signals.py           # 信号合成组件
│     GoldenCross, DeathCross, EMACross, MACross,
│     RSICross, RSIDivergence, VolumeRatio, VolumeBreakout,
│     CMFSignal, BreakoutSignal, SupportBounce, RSRSSignal
│     Future: regime signals, momentum scoring
│
├── v3_adapters.py       # 包装旧代码桥
│     V3Volatility20d, V3Momentum1m, V3Momentum3m, V3TurnoverRate
│
├── evaluation/          # 评估组件（待迁移）
│     FactorEvaluator, BatchEvalPipeline
│
├── risk/                # 风控组件（待迁移）
│     StopLoss, ConstraintCheck, TimingGate
│
├── ml/                  # ML 管道（已有）
│     LabelBuilder, MLPipeline, TrainScorePipeline
│
└── decision/            # 决策组件（待迁移）
      Ranking, Weighting, OrderGenerator
```

---

## 三、组件编写规范

### 3.1 必须遵守

1. **原地计算**：`__call__(ctx)` 只从 `ctx.panel(...)` 读数据，只返回 `pd.DataFrame`
2. **纯函数优先**：需要数值计算时，用 `primitives/` 里的函数，不要重新实现
3. **ComponentBase 继承**：必须声明 `meta`
4. **命名规范**：组件 name 用 snake_case，类名用 PascalCase
5. **同类聚文件**：同一子类的组件放同一个 .py 文件

### 3.2 最小实现示例

```python
# components/factors.py
from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Context

class Alpha158MA5(ComponentBase):
    meta = ComponentMeta(
        name="alpha158_ma5",
        category="factor",
        lifecycle="CORE",
        description="5-period SMA of close",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        close = ctx.panel("market_data")["close"]
        result = close.groupby(level="instrument").rolling(5).mean()
        result = result.reset_index(level=0, drop=True)
        return pd.DataFrame({"alpha158_ma5": result}, index=close.index)
```

### 3.3 测试标准

所有组件（不论 lifecycle）：

| 检查项 | 要求 |
|--------|------|
| 正常输入测试 | 至少 1 个 |
| 边界测试 | 空输入 / 缺面板（CORE 必须覆盖，其余可略） |
| 错误路径 | CORE → `raise`；EXPERIMENTAL/PERIPHERY → 静默跳过 |

### 3.4 当前通过 115 个测试，0 失败

---

## 四、场景 YAML 规范

```yaml
# scenario: sma_cross_demo
# purpose: 演示均线交叉策略从因子到回测的全链路
# components used: market_data, sma_20, sma_50, cross_signal
# lifecycle filter: CORE
# test: pytest tests/ml_platform/test_scenarios.py -k sma_cross_demo

pipeline:
  steps:
    - name: market_data
      component: parquet_reader
      params:
        path: "data_cache/market_data/daily.parquet"

    - name: sma_20
      component: sma_20
      depends_on: [market_data]

    - name: sma_50
      component: sma_50
      depends_on: [market_data]

    - name: cross_signal
      component: cross_signal
      depends_on: [sma_20, sma_50]

  output:
    - cross_signal
```

**YAML 即文档**：新开发者读一个 YAML 就能理解场景全貌，不需要读 800 行 pipeline 代码。

---

## 五、v2/v3/v4 清理路线图

### 5.1 立刻停止

- 不再向 v2/v3/v4 任何目录加新功能代码
- bug fix 仍可做，但修复后标记 `deprecated` 并指向 platform 版本

### 5.2 迁移优先级

| 批次 | 内容 | 状态 | 备注 |
|------|------|------|------|
| **P0a** | 已有组件（24 个 factor/signal/v3_adapter） | ✅ 已存在 | 需要 v2/v3 使用者转向 platform |
| **P0b** | IC/IR 评估 | ❌ 最优先缺失 | 核心能力，从 `evaluation/` 搬 |
| **P0c** | ML 管道（Label + Train + Inference） | ✅ 已有 | `platform/ml/` |
| **P1** | 因子 + 事件特征扩展 | ❌ 未搬 | fundamental / event |
| **P1** | 风控规则（止损 / 约束） | ❌ 未搬 | 从 `v3/rules/` |
| **P1** | 决策组件（排序 / 赋权） | ❌ 未搬 | 从 `v3/` |
| **P2** | 可视化 / 报告 | ❌ 后置 | 走 PERIPHERY |

### 5.3 清理时机

- 某功能的 platform 版本经过 1 周无报错 → 删对应 v2/v3/v4 旧代码
- 全部功能迁移完成 → 删整个 v2/v3/v4 目录

---

## 六、治理规则

### 6.1 新功能贡献流程

```
1. 已有 CORE 组件可以组合实现？
   → 直接 YAML 编排，不写代码

2. 否，需要新计算逻辑？
   → 先检查 primitives/ 是否有纯函数可用
   → 无则加入 primitives/
   → 在 periphery/ 写 PERIPHERY 组件验证

3. 被多次复用或需要正式调度？
   → 升为 EXPERIMENTAL，移入 components/

4. 长期稳定无错误？
   → 升为 CORE
```

### 6.2 什么情况属于 PERIPHERY

以下情况都直接走 PERIPHERY：

- 一次性分析报告
- 调试输出 / DataFrame 截图
- 可视化图表
- 研究笔记验证
- 与主干无关的临时脚本
- 实验性 ML 特征探索

**用完就删**。不进入 `scenarios/`，不进 `components/`。

### 6.3 禁止行为

- ❌ 向 v2/v3/v4 加新功能
- ❌ 在组件内部 import `analysis_v2.ml.platform` 整体（循环引用）
- ❌ 组件之间直接 import 对方类（只能通过 `ctx.panel()` 通信）
- ❌ PERIPHERY 组件写不返回值或副作用不可控的逻辑

---

## 七、文档体系

```
docs/
├── platform_composition_proposal.md   # 本文
├── tasks/                              # 任务模板（已有）
└── adr/                               # 架构决策记录
    └── 0001-component-composition.md   # <-- 将创建
```

### 7.1 ADR 注册

一个核心决策值得记录：

**ADR-0001: 组件组合架构**

| 维度 | 内容 |
|------|------|
| 决策 | 用 ComponentBase + PipelineBuilder 替代传统版本迭代 |
| 替代方案 | 继续 v2→v3→v4→... 的版本迭代 / 用 DAG 调度器 |
| 理由 | 每次版本迭代复制基础设施的成本 > 组件化一次性投入 |
| 后果 | 需要从 v2/v3/v4 迁移现有功能，迁移期内新旧并行 |

---

## 八、与 AGENTS.md 的一致性

本方案与现有 AGENTS.md 无冲突：

| AGENTS.md 规则 | 方案如何遵守 |
|---------------|------------|
| Layer N → N-1 单向依赖 | platform 层内 protocols → primitives → components → pipeline |
| 脚本放 scripts/（用完即删） | 强化为 periphery/，更明确的 PERIPHERY lifecycle |
| 路径常量用 config.py | 新组件只读 ctx.panel()，不需要直接路径 |
| ruff + mypy strict | 全部组件通过检查 |
| 输出约定（result.json + report.md） | 由 PERIPHERY 组件生成，不影响主干 |
| 错误处理（不盲目重试） | CORE 组件出错 → 中断；EXPERIMENTAL → 跳过；不自动重试 |

---

## 九、总结

| 从 | 到 |
|----|----|
| 版本膨胀 v2→v3→v4→... | 单主干组件库 |
| 新功能塞进现有 pipeline | YAML 编排 + 新组件 |
| 一次性分析放 scripts/ 从不清理 | PERIPHERY 组件，用完即删 |
| 理解管道需读 800 行代码 | 读 YAML 20 行依赖图 |
| 测试是巨大的端到端 | 组件单元测试 + 场景集成 |
| 文档跟不上代码 | meta 自描述 + YAML 即文档 |
| 外围功能变成历史包袱 | PERIPHERY = 用完即弃 |
