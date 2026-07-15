# 策略层壳化升级技术方案（修订版）

> 本文定义“声明式策略壳子 vs 算法策略”的实施方案。
> 修订日期：2026-07-15。
> 修订依据：对 `StrategyMeta`、`StrategyRegistry`、统一回测执行器、production
> 双份定义、regime 策略、Combined/C7/SecondBoard/RFScore7 及 PIT 数据设施的代码核查。

---

## 1. 结论

保留原方案的核心方向：

1. 静态因子组合、选股、调仓和通用风控使用声明表达。
2. 事件识别、状态模型、ML 推理、PB 分桶与 fallback 等算法继续保留代码。
3. 所有策略最终生成同一种 `date x symbol` 权重矩阵，并进入同一个回测执行器。

调整实施顺序：**先建立可执行编译链，再迁移策略**。不得先向 `StrategyMeta`
平铺大量字段，再由各调用方分别解释。

本方案不再承诺“75% 壳化率”或固定删除行数。是否壳化只由接口是否变简单、
行为是否可验证、依赖方向是否正确决定。

---

## 2. 现状基线

### 2.1 `StrategyMeta` 是元数据，不是可执行策略

`analysis_v2/strategies/config.py` 中的 `StrategyMeta` 当前有 16 个字段：

```text
name, display, group, weights, description, factors_needed, holding_periods,
version, strategy_class, author, tags, config, created_at, updated_at, status,
stop_loss_config
```

当前执行行为：

- `StrategyRegistry.get()` 只实例化非空 `strategy_class`；metadata-only 条目会报错。
- `WeightedCompositeStrategy` 接受 `name/weights/top_k`，不接受 `StrategyMeta`。
- `run_factor_strategy_backtest()` 只接收一个因子面板，不是声明式多因子入口。
- `run_strategy_backtest()` 执行预先生成的权重矩阵，是应保留的统一执行核心。

因此第一阶段必须补齐：

```text
StrategyMeta -> 编译器 -> Strategy.generate() -> weights -> run_strategy_backtest()
```

### 2.2 production 定义仍有分叉

当前至少存在两份 production 定义：

```text
analysis_v2/strategies/production/weights.py
analysis_v2/ml/platform/components/strategy/production_strategies.py
```

两者已有实质差异。例如 `P1_ConcentratedV1` 在前者是 4 因子，在后者是
6 因子；`stop_loss_config` 也不一致。在确定唯一事实来源之前，不能建立可靠的
“改造前数值基线”。

### 2.3 依赖方向

现有 ML 代码已经采用依赖倒置：ML 层生成 `ml_score_panel`，策略层消费结果，
策略层不应 import `ml.platform`。

原方案提出 `_runtime` 直接 import `ml.platform.components.fusion`，存在两个问题：

1. 形成策略运行时到应用/ML 层的反向依赖。
2. fusion 实现接收 `Context` 或长表，不符合策略运行时的面板接口。

修订后规定：纯组合算法下沉到不依赖 ML `Context` 的计算模块；ML 层和策略层
分别适配。ML 推理结果由调用方注入，不由策略运行时创建模型或管道。

### 2.4 PIT 数据限制

`stock_info`、`industry` 当前主要是 `fetch_date` 快照；ST 历史覆盖不足以支持
2018-2025 的全区间 PIT 回测。最新快照不能用于历史 universe 或行业约束，否则会
产生幸存者偏差和未来信息。

在 PIT 契约和覆盖率未通过前，universe/industry/ST 类壳化不得宣称历史数值等价。

### 2.5 当前策略分类需重新确认

- regime S1-S4 是直接实现 `Strategy` protocol 的可执行策略。
- `FScoreQualityStrategy` 当前缺少两个抽象方法，不能实例化，也未进入全局 registry。
- `CuratedComboStrategy` 未进入全局 registry，且同时承担信号构建和评估计算。
- SecondBoard、RFScore7、Combined、C7 的输入契约各不相同，不能只靠 metadata
  字段自动替代。

这些条目不得继续计入未经验证的“当前壳化率”或删除行数。

---

## 3. 设计原则

### 3.1 编译器是唯一外部 seam

新增一个深模块，调用方只需要知道两个入口：

```python
def build_strategy(
    meta: StrategyMeta,
    providers: RuntimeProviders,
) -> Strategy: ...

def run_registered_strategy(
    name: str,
    context: StrategyContext,
    *,
    backtest: BacktestConfig | None = None,
) -> StrategyBacktest: ...
```

所有字段解释、校验、算法查找和 overlay 排序都隐藏在编译器实现内。CLI、研究脚本、
smoke test 和生产回测不得分别实现一套解析逻辑。

### 3.2 `StrategyMeta` 只增加一个执行规格字段

不向 `StrategyMeta` 平铺 20 多个字段。新增一个可选字段：

```python
@dataclass
class StrategyMeta:
    # 现有字段保持不变
    spec: DeclarativeStrategySpec | None = None
```

现有使用关键字构造的注册条目无需修改。`weights` 保留为兼容输入，编译器将旧
`weights` 转换成默认 `DeclarativeStrategySpec`。

### 3.3 执行规格使用有类型的嵌套 dataclass

建议接口如下；实施前允许微调名称，但不得退化为大量 `dict[str, Any]`：

```python
from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class FactorBlendSpec:
    weights: dict[str, float]
    standardize: Literal["raw", "zscore", "rank_pct"] = "rank_pct"
    compose: Literal[
        "static", "ic_expanding", "ir_expanding", "rolling_ic", "rolling_ir",
        "risk_parity",
    ] = "static"
    window: int | None = None
    min_periods: int | None = None
    information_lag: int = 1


@dataclass(frozen=True)
class SelectionSpec:
    top_k: int = 30
    weighting: Literal["equal", "score"] = "equal"
    min_names: int = 10
    max_single_weight: float = 1.0


@dataclass(frozen=True)
class RebalanceSpec:
    mode: Literal["daily", "every_n_days", "weekly", "monthly", "signal"] = "weekly"
    every_n_days: int | None = None


@dataclass(frozen=True)
class DeclarativeStrategySpec:
    blend: FactorBlendSpec
    selection: SelectionSpec = field(default_factory=SelectionSpec)
    rebalance: RebalanceSpec = field(default_factory=RebalanceSpec)
    overlays: tuple[OverlaySpec, ...] = ()
```

负方向直接用 `FactorBlendSpec.weights` 的负值表达，不再同时维护
`weights + directional_weights + negate_factors` 三套表示。

`standardize` 表示因子值变换；`SelectionSpec.weighting` 表示入选股票后的资金分配，
二者不得复用同一个字段名。

### 3.4 overlay 使用有类型的联合类型

通用 overlay 可以包括：

```python
OverlaySpec = (
    CalendarCashOverlay
    | RegimeCashOverlay
    | BreadthOverlay
    | UniverseOverlay
    | IndustryCapOverlay
    | NearLimitUpOverlay
)
```

只有出现至少两个真实使用者、且输入数据契约明确时，才能新增通用 overlay。
单个策略特有规则继续留在 `strategy_class` 中。

### 3.5 算法策略与声明式策略的关系

规则如下：

1. `strategy_class == ""`：必须能由 `spec` 或兼容 `weights` 编译。
2. `strategy_class != ""` 且 `spec is None`：纯算法策略，保持现状。
3. `strategy_class != ""` 且 `spec is not None`：编译器先实例化算法策略，再按固定
   顺序应用通用 overlay；`spec.blend` 不得替代算法本体。
4. 算法策略不允许自行重复执行已声明的 overlay。

第三种模式必须有集成测试。无法证明 overlay 正确套用时，保持纯算法策略，不做
“部分壳化”数字宣传。

### 3.6 禁止策略层创建上层依赖

- `analysis_v2/strategies/` 不得 import `analysis_v2.ml.platform`。
- `ml_score_panel`、模型版本、特征版本由应用层准备，通过 `StrategyContext` 注入。
- 纯 IC/IR/risk-parity kernel 不依赖 ML `Context`、registry 或文件系统。
- 数据加载通过 provider seam 注入；kernel 不直接创建 `FactorCache`。

---

## 4. 运行契约

### 4.1 `StrategyContext`

声明式编译器和算法 adapter 使用同一上下文：

```python
@dataclass(frozen=True)
class StrategyContext:
    factor_panels: dict[str, pd.DataFrame]
    close_panel: pd.DataFrame
    market_panels: dict[str, pd.DataFrame] = field(default_factory=dict)
    returns_panel: pd.DataFrame | None = None
    ml_score_panel: pd.DataFrame | None = None
    as_of_meta: AsOfMeta | None = None
```

`as_of_meta` 只暴露按日期查询的接口，不暴露“最新快照 DataFrame”。

### 4.2 固定处理顺序

所有声明式策略遵循以下顺序：

```text
1. 对齐日期和股票列
2. as-of universe 过滤
3. 因子方向与横截面标准化
4. 静态/动态因子合成
5. 条件信号或算法策略输出候选分数
6. Top-K/阈值选择
7. 行业上限与单票权重约束
8. breadth/regime/calendar 现金比例
9. 调仓日采样与持仓前向填充
10. 执行 lag/T+1
11. 交易成本、止损和组合级风险处理
```

每个阶段的输入输出均为显式面板或权重矩阵。某个 overlay 若需要改变顺序，必须定义
新的策略算法，而不是通过 `dict` 参数隐式插队。

### 4.3 执行 lag 只能应用一次

当前需要先审计两条路径：

- `run_factor_strategy_backtest()` 在进入 runner 前 shift 权重。
- `run_strategy_backtest()` 内部仍有执行权重/收益对齐逻辑。

M0 必须用单股票确定性用例锁定“第 t 日信号在哪一天产生收益”，并把 lag 的唯一
所有权放到统一执行器。壳化迁移不得在未锁定该契约时比较 Sharpe。

### 4.4 缺失数据行为

统一规则：

- 必需因子全部缺失：返回结构化错误，不静默空仓。
- 部分因子缺失：仅当 spec 明确 `allow_partial=True` 时重新归一化。
- PIT provider 覆盖不足：任务失败并报告覆盖日期，不回退到最新快照。
- 未注册算法名：配置加载时失败，不等到回测中途报 `KeyError`。
- ML score 缺失：由策略声明选择“失败”或“禁用 ML fallback”；不得默认用 composite
  冒充 ML 评分。

---

## 5. 文件结构

目标结构：

```text
analysis_v2/strategies/
├── config.py                    # StrategyMeta + spec 类型
├── compiler.py                  # build_strategy，唯一字段解释入口
├── context.py                   # StrategyContext / RuntimeProviders
├── protocol.py                  # Strategy + 权重矩阵契约
├── registry.py                  # 唯一策略 registry
├── runtime/
│   ├── blend.py                 # 调用纯组合 kernel
│   ├── selection.py             # Top-K / score weighting
│   ├── rebalance.py
│   └── overlays/
│       ├── calendar.py
│       ├── regime.py
│       ├── breadth.py
│       ├── universe.py
│       ├── industry.py
│       └── limit_up.py
├── adapters.py                  # 现有 adapter 路径先保持稳定
├── production/                  # canonical production 声明
├── regime/                      # 未迁移前保留现有算法策略
├── legacy/                      # 调研后逐个决定
└── composite/                   # CombinedStrategy 保持算法策略

analysis_v2/factors/combination/
├── static.py                    # 纯静态组合
├── information_weighted.py      # expanding/rolling IC/IR，无前视
└── risk_parity.py               # 纯 risk-parity kernel
```

首轮不把 `adapters.py` 改为包，避免无业务收益的 import 路径迁移。只有文件确实过大且
出现两个以上独立 adapter 维护需求时再拆分。

---

## 6. 分阶段实施

每个阶段按“接口/实现/调用方/测试”的垂直切片提交。不得把所有 dataclass 字段先放入
一个 commit，再在后续 commit 中补读取端。

### M0：锁定现状与唯一事实来源

目标：建立可以信任的迁移起点。

工作项：

1. 比较两份 production 定义，逐项确定 canonical 值。
2. 将 `ml/platform/.../production_strategies.py` 变为 canonical registry 的兼容 re-export，
   或删除重复定义；不再维护第二份权重表。
3. 统一 `stop_loss_config` 的实际类型和序列化类型。
4. 建立 registry 完整性测试：名称、权重、因子、版本和可执行状态。
5. 建立执行 lag 确定性测试，确认 T+1 只应用一次。
6. 选定迁移基准数据版本和日期范围，记录数据 manifest/git SHA。

验收：

- 同一策略从 canonical 和兼容 import 得到同一对象或同值对象。
- P1 等已分叉策略不再有两套权重。
- 单股票 lag 测试精确通过。
- 不改变策略行为，完整非慢速测试通过。

### M1：声明式编译器最小闭环

目标：只支持静态因子组合，但跑通真正的端到端路径。

工作项：

1. 新增 `DeclarativeStrategySpec`、`StrategyContext`、`build_strategy()`。
2. 将旧 `StrategyMeta.weights` 编译为默认 `rank_pct + static + top_k=30`。
3. `StrategyRegistry` 增加 `build(name, providers)`；保留现有 `get()` 兼容语义。
4. 新增 `run_registered_strategy()`，最终调用 `run_strategy_backtest()`。
5. 用一个现有静态策略做 tracer-bullet 迁移，不批量改 production。

验收比较顺序：

1. 每日 composite score。
2. 每日目标权重。
3. 每日实际持仓和换手。
4. 每日净收益。
5. 最后才比较 Sharpe/MaxDD。

前四项应在明确浮点容差内逐元素相等，不能只用汇总指标掩盖差异。

### M2：静态策略迁移

目标：迁移明确属于“固定因子组合 + 固定选股规则”的策略。

候选：

- regime S3。
- production 中真实执行语义就是静态 rank composite 的条目。
- CuratedCombo 的信号构建部分，但先把 IC/LS/MaxDD 评估迁到 `FactorEval`。

注意：

- `FScoreQualityStrategy` 当前不可实例化且未注册，先修复或归档其身份，不计入迁移。
- CuratedCombo 的 tier 缺失因子重分配必须进入 spec 或保持算法实现，不能简单展平。
- `top_k`、调仓频率、T+1、单票上限必须进入执行规格，不能继续只写在 description。

验收：逐日权重等价；删除类体前至少保留一个版本的 import shim，并测试旧符号存在。

### M3：动态组合 kernel

目标：支持 IC/IR/risk-parity，但不产生 strategies -> ml.platform 依赖。

工作项：

1. 从现有 fusion 实现中抽取纯 kernel，输入为对齐后的面板和历史收益。
2. `rolling_*` 强制 `information_lag >= 1`。
3. 全期 IC/IR 不允许用于回测期内权重；改为 expanding、固定训练窗或显式离线校准权重。
4. `ml.platform` 原组件改为调用同一 kernel。
5. 声明式 runtime 也调用同一 kernel。

候选迁移：F1-F4 和 regime S2，但需逐个明确原行为：

- 如果修复了前视或 lag，必须升级策略版本并标记“行为修复”，不宣称数值等价。
- F1-F4 当前 registry 只有名称/因子，没有统一可执行基线，应先用已有研究脚本生成
  锁定基准。

### M4：无 PIT 依赖的通用 overlay

目标：先实现不依赖历史快照的 overlay。

首批只考虑：

- `CalendarCashOverlay`。
- 使用 close panel 可重算的 `RegimeCashOverlay`。
- 明确输入 breadth panel 的 `BreadthOverlay`。

候选迁移：P7、regime S4、P6v2。每个 overlay 必须有两个层次的测试：纯函数测试和
编译后策略集成测试。

### M5：PIT universe 与行业约束

目标：建立 as-of 数据契约后再迁 universe 规则。

前置条件：

1. `UniverseProvider.members(date, universe_name)` 支持历史指数成分。
2. `SecurityStatusProvider.at(date)` 支持 ST、上市日、退市状态。
3. `IndustryProvider.at(date, level)` 支持历史行业分类或明确可接受的代理口径。
4. 覆盖率报告能显示每个 provider 的最早/最晚日期和缺口。

只有前置条件通过，才实现 `UniverseOverlay`、`IndustryCapOverlay` 和历史等价测试。
否则保留 RFScore7 等算法策略，不使用最新快照伪造 PIT 结果。

### M6：事件、ML 与算法策略

默认保留代码：

- SecondBoard：跨日涨停识别、成交量确认和 sentiment gate。
- RFScore7PB10：PB 分桶、primary/fallback、Piotroski 排序。
- CombinedStrategy：双阈值与 ML score 消费。
- C7：regime-adaptive IC blending。
- Kalman、RSRS、ETF 两层轮动、hybrid human picks。

可以抽取已经有两个使用者的通用 overlay，但不得为了提高“壳化率”把算法参数全部
搬成 metadata 字段。

CombinedStrategy 的 ML 输入继续由应用层准备：

```text
ml.platform -> ml_score_panel -> StrategyContext -> CombinedStrategy
```

不得改为：

```text
strategies.runtime -> import ml.platform -> 创建/执行模型
```

### M7：legacy 与 ETF 调研后决策

先完成逐文件 inventory，记录：

```text
输入数据 | 状态 | 选股算法 | 调仓 | 风控 | PIT 依赖 | 输出 | 当前测试
```

再按以下标准分类：

- 纯声明：已有 spec 足以表达，且逐日权重可锁定。
- overlay + 算法：保留 `strategy_class`，只复用已经存在的通用 overlay。
- 纯算法：保持现状。
- 无法运行/无注册/无数据：先修复或归档，不做壳化。

不为单个 legacy 策略新增通用字段。至少两个真实策略需要同一行为，且抽取后接口更小，
才允许扩展 spec。

---

## 7. 测试与守门

### 7.1 编译器契约测试

```text
tests/strategies/test_strategy_compiler.py
```

覆盖：

- 旧 `weights` 条目可编译。
- `spec` 条目可编译。
- 缺失算法、非法参数、冲突配置在编译期失败。
- `strategy_class + spec.overlays` 按固定顺序执行。
- metadata-only 但无 `weights/spec` 的条目失败。

### 7.2 行为等价测试

每个迁移策略保存小型确定性 fixture，比较：

- 分数面板。
- 候选股票。
- 目标权重。
- 执行权重。
- 换手与成本。
- 日收益序列。

汇总指标只做二级检查。动态策略如果修复前视，使用版本化的预期结果，不要求和有问题的
旧实现相等。

### 7.3 无前视测试

对动态组合和 PIT provider 使用 prefix-invariance：

1. 用数据前缀运行至日期 t。
2. 向输入追加 t 之后的数据。
3. 再运行并断言 t 及之前的输出不变。

该测试比单纯检查代码中是否存在 `shift(1)` 更可靠。

### 7.4 数据契约测试

- provider 不得回退最新快照。
- 请求覆盖外日期必须失败并给出覆盖范围。
- 股票代码大小写和交易所后缀在 seam 内统一。
- 行业/ST/指数成分按 as-of 日期返回。

### 7.5 静态守门

守门规则在 M1 编译器可用后再启用：

1. 新增 metadata-only 策略必须能被 `build_strategy()` 编译。
2. 新增 `strategy_class` 必须有至少一个 smoke test。
3. `analysis_v2/strategies/` 禁止 import `analysis_v2.ml.platform`。
4. production 不允许 `{"__xxx_filter__": 1.0}` 占位符。
5. 新增 `BaseStrategy` 子类使用基线 allowlist 做增量检测，不扫描后直接要求历史代码清零。

原方案的“所有 `strategy_class=` 必须登记到 shim 文档”取消。`strategy_class` 是正式
算法扩展点，不等于待删除 shim。

---

## 8. Shim 与兼容策略

shim 必须保留旧模块的同名公开符号：

```python
"""Compatibility shim for the declarative S3 strategy."""

from analysis_v2.strategies.compiler import build_registered_strategy


class FscoreQualityStrategy:
    """Deprecated compatibility wrapper."""

    def __new__(cls, *args, **kwargs):
        warnings.warn(..., DeprecationWarning, stacklevel=2)
        return build_registered_strategy("S3_FscoreQuality", *args, **kwargs)
```

不能把旧类名替换成一个不同名称的 compose 函数。shim 退役条件：

1. 仓库内无旧 import。
2. 至少经过一个明确版本周期。
3. 兼容测试已迁移。
4. changelog 记录删除。

---

## 9. Commit 与验收规则

不再规定“一个优先级一个 commit”，也不预估固定 30 个 commit。每个 commit 应是可回退的
垂直切片，例如：

```text
1. canonical production registry + parity tests
2. execution lag contract + runner fix
3. static spec + compiler + one tracer strategy
4. registry build entry + CLI integration
5. static strategy N migration + old/new weight parity
```

每个 commit 最低检查：

```bash
uv run pytest -v -m "not slow"
uv run ruff check .
uv run mypy analysis_v2/
```

数据相关慢测按对应里程碑单独运行，并记录数据 manifest。调试脚本放
`scripts/debug/`，阶段完成后删除；长期 smoke 应写成 pytest，不保留依赖本机数据的脚本。

---

## 10. 风险与回退

| 风险 | 处理 |
|---|---|
| production 基线分叉 | M0 先统一事实来源，未统一不迁移 |
| 执行 lag 重复 | 单股票确定性测试锁定唯一所有权 |
| 动态 IC/IR 前视 | expanding/rolling + information lag；prefix-invariance 测试 |
| 策略层反向依赖 ML | provider 注入；纯 kernel 下沉 |
| PIT 覆盖不足 | 明确失败，不回退最新快照 |
| overlay 顺序改变行为 | 编译器固定顺序，逐日权重测试 |
| spec 再次膨胀 | 至少两个使用者 + typed spec + 接口深度评审 |
| shim 名存实亡 | 旧符号 import/实例化兼容测试 |
| 算法被配置化后更难理解 | 保留 `strategy_class`，不追求壳化率 |

回退单位是一个可独立验证的垂直切片。不得在 M0/M1 失败时继续批量迁移后续策略。

---

## 11. 里程碑汇总

| 里程碑 | 交付物 | 进入条件 | 完成条件 |
|---|---|---|---|
| M0 | 唯一 registry + lag 契约 + 基线 | 当前代码 | parity 与 lag 测试通过 |
| M1 | spec + compiler + runner 入口 | M0 | 一个静态策略端到端通过 |
| M2 | 静态策略迁移 | M1 | 逐日权重/收益等价 |
| M3 | 无前视动态组合 kernel | M1 | prefix-invariance 通过 |
| M4 | calendar/regime/breadth overlay | M1 | 两类测试通过 |
| M5 | PIT universe/industry | PIT 数据可用 | 覆盖率与 as-of 测试通过 |
| M6 | 算法策略接入/保留 | M1 | adapter/输入契约测试通过 |
| M7 | legacy/ETF 决策 | inventory 完成 | 每个策略有明确归类 |

M0 和 M1 是后续工作的硬前置。M3、M4 在 M1 后可独立推进；M5 受 PIT 数据工程约束，
不得用缩小测试范围或最新快照规避。

---

## 12. 决策记录

- 接受声明式策略与算法策略长期共存。
- `strategy_class` 是正式扩展点，不是技术债标签。
- 编译器是字段解释和 overlay 排序的唯一 seam。
- `StrategyMeta` 只增加一个 `spec` 字段，复杂配置使用有类型的嵌套 dataclass。
- 不保留 `weights/directional_weights/negate_factors` 三套方向表示。
- 不允许 strategies 直接依赖 ml.platform。
- 不允许历史回测用最新行业/ST/universe 快照。
- 不以删除文件数、代码行数或壳化率作为验收目标。
- 数值验证优先比较逐日权重和收益序列，汇总指标只做辅助。
