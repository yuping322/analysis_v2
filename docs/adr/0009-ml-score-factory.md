# ADR-0009: ml 定位收敛 — 独立分数工厂，文件契约交付，策略层零耦合

> **状态**: 已采纳（Phase 1-4 已实施，Phase 5 为后续工作） | **类别**: ADR | **更新**: 2026-07-18

**决策者**: 用户（2026-07-18 会话拍板）

---

## 背景

`ml/`（约 3.3 万行，主体在 `ml/platform`）的定位长期尴尬：

1. **历史野心与现行架构相反**。`ml/platform/ROADMAP.md` 规划把 `evaluation/`、
   `backtesting/`、`timing_engine/`、风控规则、可视化全部搬进 platform，最终
   "删 v2/v3/v4"——一个想自成体系的平行平台。这与 ADR-0003（策略唯一家）、
   ADR-0005（唯一执行核心）方向完全相反，而后两者已实施且有架构测试守护。
2. **依赖倒置只建了一半**。`StrategyContext.ml_score_panel` 消费端存在，但
   `run_ml_scoring` 的唯一调用方是 platform 自己的包装组件——ML 分数自产自销，
   没有任何主链入口消费它。更糟的是 `run_ml_scoring` 构造 `MLPipeline` 时不传
   `model_path`，推理路径必然抛 `FileNotFoundError` 再被 fallback 吞掉：
   这条通路事实上是死的。
3. **自我定位混乱**。`ml/__init__.py` 把整包标 DEPRECATED，同时宣称
   "主干在 platform（唯一入口）"。
4. platform 内与 `strategies/`、`backtesting/` 重复的组件
   （strategy 注册表 shim、rules、portfolio 优化器）残留着平行世界的痕迹。

## 决策

### 1. ml 是独立旁挂包（sidecar），与主链的唯一接口是**文件**，不是 import

ml 的定位从"下一代全平台"收敛为**分数工厂**：训练模型、产出分数与权重、
管理模型生命周期（训练 → 注册 → 打分 → 漂移/衰减监控 → 再训练）。

- 主链（`strategies/` / `backtesting/` / CLI 主路径）**不 import ml 的任何符号**；
- ml 的产物以 Parquet 文件落盘，由使用者**手动搬运**进主链消费；
- ml 侧建仓（选股/调仓）合法（ADR-0005 规则 4 不变），但执行数学仍唯一委托
  `backtesting/strategy_runner.py::execute_weights`。

### 2. ml 的合法产出收敛为两种，以 `ml/contract.py` 为正式契约

| 产出 | 形态 | 落盘位置 | 主链消费方式 |
|---|---|---|---|
| **ScorePanel** | date × symbol 分数宽表（`core/contracts.py::validate_score_panel`） | `data_cache/ml_data/score_panels/<name>.parquet` | 作为普通因子面板参与研究，或由 ml 侧自行建仓 |
| **Weights** | date × symbol 权重宽表（`validate_weights`） | `data_cache/ml_data/weights/<name>.parquet` | 手动搬运 → `execute_weights(load_weights(name), returns)` |

契约 API（`analysis_v2.ml` 根导出）：

```python
from analysis_v2.ml import (
    train_and_score,      # (factor_panels, model_path=...) -> ScorePanel（可选落盘）
    to_score_panel,       # 长表/宽表归一化为合法 ScorePanel
    save_score_panel, load_score_panel,
    export_weights, load_weights,
)
```

第三条产出通道不变：ML 衍生因子作为普通 FactorPanel 进入 `evaluation/` 与
fusion 流程，接受与手工因子完全相同的 IC/FDR 标准——ml 侧不得另设一套
与主链不可比的评估结论。

### 3. 策略层与 ml **零耦合**（替代 CLAUDE.md 旧规则 3 的依赖倒置形态）

旧形态"策略经 `ml_score_panel` 字段消费 ML 分数"废止：

- `StrategyContext` 删除 `ml_score_panel` 字段；
- `strategies/composite/combined.py::CombinedStrategy` 退化为**纯组合双分数
  一致性策略**（composite 主分数 + composite 派生次分数，双阈值取交集）——
  对注册表内所有现存调用行为不变（它们从不传 ML 面板）；
- "composite + 真 ML 分数"的共识建仓整体迁至 ml 侧
  （`ml/platform/components/strategy/strategy.py`），复用 strategies 侧
  `combine()` 的通用双阈值数学（`combine` 只是两个分数框的运算，无 ML 依赖）；
- 架构守护：`tests/test_architecture.py::test_strategies_has_no_ml_score_channel`
  断言 `strategies/` 源码内 `ml_score_panel` 出现次数为 0，
  与既有 `test_strategies_does_not_import_ml` 双保险。

### 4. `ml/platform/ROADMAP.md` 废止

"吞并 evaluation/backtesting/timing"的迁移路线图作废，文件保留但顶部标
Deprecated 并指向本 ADR。platform 的组件框架（Component/PipelineBuilder）
继续为分数工厂服务，不再以替代主链为目标。

### 5. 通用能力迁出 ml（防丢失），落到正确的层

**Phase 4（本次实施）**——与 ML 无关的通用评估数学迁至
`evaluation/robustness/`（Layer 1），原路径保留 re-export shim 兼容旧 import：

| 原位置（`ml/platform/evaluators/`） | 新家（`evaluation/robustness/`） | 内容 |
|---|---|---|
| `metrics_daily.py` | `metrics_daily.py` | IC/收益日频指标汇总 |
| `stability.py` | `stability.py` | 滚动稳定性、分年度分析 |
| `bootstrap.py` | `bootstrap.py` | block bootstrap IC 显著性 |
| `capacity.py` | `capacity.py` | 容量衰减估计 |
| `redundancy.py` | `redundancy.py` | 因子冗余/相关性分析 |
| `walk_forward.py` | `walk_forward.py` | 因子 walk-forward 评估 |

同时把 `ml/platform/components/rules/`、`components/portfolio/` 的组件协议
import 从 `analysis_v2.ml.platform`（根转发）改指 `analysis_v2.core.component`
（协议本就定义在 Layer 0），使这些模块随时可整体搬迁而无 platform 依赖。

**Phase 5**：

5A（已实施）— platform 内并行的**策略定义**收敛为单源：`jq_strategies`/
`migrated_jq_strategies`/`production_strategies` 改为从 `strategies/` 薄再导出
（30+ 调用点不动）。production 两份漂移已"先合并再收敛"：ml 独有的
P14*/结构化 stop-loss 覆盖层/3 个因子表达式并入 `strategies/production`，
strategies-only 的 E1/P13 补齐 stop-loss。`dedup_strategies` 为 ml 独有且零
消费者，保持不动。`strategy_registry`/`config` 早已是 shim。

5B（**审计后否决搬迁**，2026-07-18）— 原计划把 `components/rules/`、
`components/portfolio/` 搬进 `backtesting/` 并与 `backtesting/risk_*.py`、
`optimization.py` 合并去重。逐文件审计推翻了这个前提：

- `rules/`（约 2187 行）是平台**原创** Component 逻辑（`stop_loss_rules`
  自述 "zero offset from Strat11 source"，是门控/覆盖层），**不是**
  `backtesting/risk_*.py`（`StopLossManager` 交易环集成）的重复实现；
- `portfolio/` 是 `TopNEqualWeightOptimizer`（top-N 等权选股），与
  `backtesting/optimization.py`（MVO/风险平价/Black-Litterman）算法完全不同，
  也非重复；
- 二者均**无任何 live 管线调用**（仅 `test_architecture` 深导入冻结清单引用），
  属休眠的平台 Component 库。

结论：搬进 backtesting 不消除任何重复（Phase 5 的初衷），反而要把平台
`Context` 协议下沉到 core、把 Component 框架代码压进不使用 Component 的
Layer 2 —— 净负收益。因此**不搬**。这些模块作为平台 Component 库保留在
`ml.platform`（框架本就在 ml）；若确认长期不用，后续可直接**删除**（比搬迁
更干净），但删除是独立决定。P4 已把它们的组件协议 import 指向
`core.component`，无 platform 根依赖，保留此状态即可。

**Phase 5 其余（后续，按优先级）**：

1. `components/fusion/` 组合器 → 独立 fusion 门面（对应
   `docs/design/cli_capability_alignment_20260715.md` §9 动词 5 `combine`）；
2. `platform/mining/ga_runner` 等 → `mining/`；
3. `ml/` 顶层旧模块（`factor_combo`、`pipelines/`、`quant_lab_pipeline`）
   评估合并进 platform 或退役。

ml **保留**且属于其护城河的能力：训练基础设施（feature/label、
walk-forward OOF、anti-overfit 包装）、`ModelRegistry` 版本管理、
`monitoring/`（drift/decay）、alpha_lab 研究管线、A+ 因子评级
（`a_plus_grader` 等 alpha-lab 专属评估器留在 ml）。

### 6. 正名

`ml/__init__.py` 去掉整包 DEPRECATED 自我否定，docstring 改为分数工厂定位，
根导出契约 API。platform 之外旧模块的弃用标注保留。

## 影响面

- `analysis_v2/api/__init__.py` 的 baseline 查找从
  `ml.platform.components.strategy.strategy_registry`（shim）改为直接
  `strategies.registry`（唯一家）；
- `core/contracts.py::validate_score_panel` docstring 更新为文件契约表述；
- CLAUDE.md 硬规则 3 改写为零耦合 + 文件契约表述（规则 4 不变）。

## 验证

- `tests/test_architecture.py::test_strategies_has_no_ml_score_channel`（新增）；
- `tests/test_architecture.py::test_ml_root_exports_contract`（新增）；
- 既有 `test_strategies_does_not_import_ml`、
  `test_ml_backtest_components_delegate_execution_core` 保持通过；
- `tests/ml_platform/`、`tests/test_strategy_migration/`、`tests/contracts/`
  等套件回归，shim 保证旧 import 路径全部可用；
- `tests/ml/test_contract.py`（新增）覆盖契约 IO 与归一化。
