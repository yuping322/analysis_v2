# alpha_lab + platform 合并方案

## 1. 现状分析

### 1.1 两个模块的定位

| 维度 | alpha_lab | platform |
|---|---|---|
| 行数 | ~4500 (18 文件) | ~3500 (38 文件) |
| 测试 | 5 个测试文件 (in-tree) | 8 个测试文件 (`tests/ml_platform/`) |
| 外部消费者 | `cli_commands/alpha_lab.py`, `scripts/debug/` | `ml/__init__.py` |
| 核心抽象 | 顺序函数管道 (Step 1→7) | `Component` 协议 + DAG `PipelineBuilder` |
| 数据模型 | MultiIndex `(date, symbol)` + 宽面板 | `Context` 含多个命名 `Panel` |
| 表达式形态 | 字符串 AST eval (动态求值) | `ComponentBase` 子类 (静态定义) |

### 1.2 外部引用（需在不破坏的前提下迁移）

```
alpha_lab 的消费者:
  cli_commands/alpha_lab.py  ──→ alpha_lab/cli.py → alpha_lab/pipeline.py → ...
  scripts/debug/diagnose_base_factors.py
  scripts/debug/eval_base_factors.py
  (platform 桥接层: 我新加的 4 个 adapter)

platform 的消费者:
  ml/__init__.py  ──→ platform/PipelineBuilder, Context, registry
  tests/ml_platform/*  (8 个测试文件)
```

### 1.3 问题诊断

上轮方案只做了"桥接层"（platform 用 4 个 Component 包装 alpha_lab 函数）。用户反馈"不够清晰"——桥接层没有消除重复，只是加了一层 redirect。真正的问题：

1. **alpha_lab 的核心能力（GA mining、A+ grading、safe_eval、walk-forward）没有融入 platform 的组件生态**——它们仍藏在 alpha_lab/ 目录里，platform 用户要额外 import
2. **alpha_lab 的 `pipeline.run()` 是 400 行顺序管线**——与 platform 的 DAG PipelineBuilder 是两种执行模型，用户不知道选哪个
3. **`safe_eval_factor` 在 platform 里有两种入口**——`platform/primitives/expression.py` 引用层 vs alpha_lab 原始位置，设计模糊
4. **alpha_lab 的 CLI (`analysis-v2 alpha-lab run`) 与 platform 的 CLI 没有融合**

---

## 2. 目标架构

合并后的 `ml/` 目录：

```
analysis_v2/ml/
├── __init__.py                       # 统一入口,暴露全平台符号
│
├── platform/                         # ← 唯一框架核心
│   ├── __init__.py                   #   公开 API
│   ├── protocols/                    #   Component / Context / Order 协议 (不动)
│   ├── registry.py                   #   ComponentRegistry (不动)
│   ├── pipeline/
│   │   ├── builder.py                #   PipelineBuilder (不动)
│   │   └── scenario.py               #   新增: Scenario 运行器
│   ├── primitives/                   #   纯函数算子 (表达式求值移入)
│   │   ├── expression.py             #   ← safe_eval + 表达式复杂度
│   │   ├── panel_ops.py              #   ← 新增: wide/multiindex 面板工具
│   │   ├── ma.py / returns.py / ...  #   已有
│   ├── components/                   #   预置组件
│   │   ├── factor_wrappers.py        #   已有
│   │   ├── signal_wrappers.py        #   已有
│   │   ├── v3_adapters.py            #   已有
│   │   └── universe.py               #   ← 新增: 股票池组件 (来自 alpha_lab/data/universe)
│   ├── evaluators/                   #   ← 新增: 评估器组件族
│   │   ├── __init__.py
│   │   ├── core.py                   #   IC/IR/IC序列 计算 (来自 alpha_lab grading/multi_period)
│   │   ├── anti_overfit.py           #   抗过拟合检测 (来自 alpha_lab grading/anti_overfit_wrap)
│   │   ├── walk_forward.py           #   Walk-forward 验证 (来自 alpha_lab evaluation/walk_forward)
│   │   ├── a_plus_grader.py          #   A+ 复合评级 (来自 alpha_lab grading/a_plus_grader)
│   │   ├── pool_grader.py            #   跨池评分 (来自 alpha_lab grading/pool_grader)
│   │   └── grade_thresholds.py       #   评级阈值 (来自 alpha_lab grading/grade_thresholds)
│   ├── miners/                       #   ← 新增: 挖掘组件族
│   │   ├── __init__.py
│   │   ├── ga_runner.py              #   GA 挖掘 (来自 alpha_lab mining/ga_runner)
│   │   └── multi_period_ga.py        #   多周期 GA (来自 alpha_lab mining/multi_period_ga)
│   ├── adapters/                     #   数据适配器
│   │   ├── parquet.py                #   已有
│   │   └── panel_loader.py           #   ← 新增: factors_all 面板加载 (来自 alpha_lab data/)
│   ├── ml/                           #   ML 管道 (不动)
│   │   ├── label_builder.py
│   │   └── model_pipeline.py
│   ├── scenarios/                    #   YAML 场景 (不动)
│   │   ├── loader.py
│   │   └── alpha_lab.yaml           #   ← 新增: 替代 alpha_lab/pipeline.py
│   ├── registry/                     #   ← 新增: 因子注册表
│   │   └── alpha_lab.py              #   ALChampionRegistry (来自 alpha_lab/registry.py)
│   ├── reporting/                    #   ← 新增: 报告生成
│   │   └── alpha_lab.py              #   报告生成 (来自 alpha_lab/reporting.py)
│   └── bridge.py                     #   回测桥接 (已有, 合并 backtest_runner)
│
├── alpha_lab/                        # ← 保留但标记 deprecated
│   └── ...                           #   所有文件变为 platform 的引用层
│                                     #   每个 .py 只做 re-export
```

---

## 3. 逐符号映射表

### 3.1 alpha_lab 所有公开符号 → target

| 来源文件 | 符号 | 目标模块 | 迁移方式 |
|---|---|---|---|
| `config.py` | `AlphaLabConfig` | `platform/miners/ga_runner.py` | 内联到 GA runner |
| `config.py` | `APlusCriteria` | `platform/evaluators/a_plus_grader.py` | 内联 |
| `data/panel_loader.py` | `load_factor_panel` | `platform/adapters/panel_loader.py` | 文件迁移 |
| `data/panel_loader.py` | `list_available_factors` | `platform/adapters/panel_loader.py` | 文件迁移 |
| `data/universe.py` | `get_pool_symbols` | `platform/components/universe.py` | 文件迁移 |
| `data/universe.py` | `list_pools` | `platform/components/universe.py` | 文件迁移 |
| `data/wide_panel.py` | `build_wide_panel` | `platform/primitives/panel_ops.py` | 文件迁移 |
| `data/wide_panel.py` | `multiindex_to_wide` | `platform/primitives/panel_ops.py` | 文件迁移 |
| `evaluation/safe_eval.py` | `safe_eval_factor` | `platform/primitives/expression.py` | 已桥接，删除原文件 |
| `evaluation/safe_eval.py` | `safe_eval_series` | `platform/primitives/expression.py` | 已桥接，删除原文件 |
| `evaluation/safe_eval.py` | `safe_eval_wide` | `platform/primitives/expression.py` | 已桥接，删除原文件 |
| `evaluation/full_evaluator.py` | `evaluate_factor` | `platform/evaluators/core.py` | 迁移 |
| `evaluation/full_evaluator.py` | `FactorEvalResult` | `platform/evaluators/core.py` | 迁移 |
| `evaluation/backtest_runner.py` | `run_backtest` | `platform/bridge.py` | 合并到已有 bridge |
| `evaluation/backtest_runner.py` | `BacktestSummary` | `platform/bridge.py` | 合并到已有 bridge |
| `evaluation/walk_forward.py` | `walk_forward_eval` | `platform/evaluators/walk_forward.py` | 迁移 |
| `evaluation/walk_forward.py` | `WalkForwardSummary` | `platform/evaluators/walk_forward.py` | 迁移 |
| `grading/grade_thresholds.py` | `get_grade` | `platform/evaluators/grade_thresholds.py` | 迁移 |
| `grading/multi_period.py` | `compute_period_stats` | `platform/evaluators/core.py` | 迁移 |
| `grading/multi_period.py` | `PeriodICStats` | `platform/evaluators/core.py` | 迁移 |
| `grading/pool_grader.py` | `evaluate_pools` | `platform/evaluators/pool_grader.py` | 迁移 |
| `grading/pool_grader.py` | `PoolScore` | `platform/evaluators/pool_grader.py` | 迁移 |
| `grading/anti_overfit_wrap.py` | `run_anti_overfit` | `platform/evaluators/anti_overfit.py` | 迁移 |
| `grading/anti_overfit_wrap.py` | `AntiOverfitSummary` | `platform/evaluators/anti_overfit.py` | 迁移 |
| `grading/a_plus_grader.py` | `grade_a_plus` | `platform/evaluators/a_plus_grader.py` | 迁移 |
| `grading/a_plus_grader.py` | `APlusScore` | `platform/evaluators/a_plus_grader.py` | 迁移 |
| `mining/complexity.py` | `count_expression_complexity` | `platform/primitives/expression.py` | 合并到 expression |
| `mining/complexity.py` | `expr_depth` | `platform/primitives/expression.py` | 合并到 expression |
| `mining/ga_runner.py` | `run_ga` | `platform/miners/ga_runner.py` | 迁移 |
| `mining/ga_runner.py` | `GARunResult` | `platform/miners/ga_runner.py` | 迁移 |
| `mining/multi_period_ga.py` | `run_multi_period_ga` | `platform/miners/multi_period_ga.py` | 迁移 |
| `mining/multi_period_ga.py` | `MultiPeriodGAResult` | `platform/miners/multi_period_ga.py` | 迁移 |
| `pipeline.py` | `run()` | `platform/scenarios/alpha_lab.yaml` | 重写为 Scenario |
| `pipeline.py` | `AlphaLabResult` | `platform/scenarios/alpha_lab.py` | 场景运行结果 |
| `registry.py` | `ALChampionRegistry` | `platform/registry/alpha_lab.py` | 迁移 |
| `registry.py` | `APlusChampionFactor` | `platform/registry/alpha_lab.py` | 迁移 |
| `reporting.py` | `generate_report` | `platform/reporting/alpha_lab.py` | 迁移 |

### 3.2 已存在的平台桥接层处理

上轮新增的 4 个 adapter 将改为直接引用目标位置 (而非 alpha_lab/ 原始位置):

```
platform/alpha_lab/adapters/  ← 删除
  ├── ga_mining.py            →   platform/miners/alpha_lab_component.py
  ├── a_plus_grading.py       →   platform/evaluators/alpha_lab_component.py
  ├── safe_eval.py           →   platform/primitives/safe_eval_component.py
  └── walk_forward.py        →   platform/evaluators/walk_forward_component.py
```

每个目标是：将领域函数包装为 Component 并注册到 ComponentRegistry。

---

## 4. 分阶段迁移

### Phase 0: 基础设施迁移（无行为变更）

**目标**: 把 alpha_lab 的纯函数（不依赖 `pipeline.py` 和 `cli.py`）搬到 platform，通过引用层保持兼容。

| # | 操作 | 源文件 | 目标文件 | 验证 |
|---|---|---|---|---|
| 0.1 | 新建目录 | — | `platform/evaluators/` | `ls` |
| 0.2 | 新建目录 | — | `platform/miners/` | `ls` |
| 0.3 | 新建目录 | — | `platform/registry/` | `ls` |
| 0.4 | 新建目录 | — | `platform/reporting/` | `ls` |
| 0.5 | 迁移文件 | `data/wide_panel.py` | `platform/primitives/panel_ops.py` | `pytest` |
| 0.6 | 迁移文件 | `data/universe.py` | `platform/components/universe.py` | `pytest` |
| 0.7 | 迁移文件 | `data/panel_loader.py` | `platform/adapters/panel_loader.py` | `pytest` |
| 0.8 | 迁移文件 | `mining/complexity.py` | 合入 `platform/primitives/expression.py` | `pytest` |
| 0.9 | 迁移文件 | `evaluation/safe_eval.py` | 合入 `platform/primitives/expression.py` | `pytest` |
| 0.10 | 迁移文件 | `grading/grade_thresholds.py` | `platform/evaluators/grade_thresholds.py` | `pytest` |
| 0.11 | 迁移文件 | `grading/multi_period.py` | `platform/evaluators/core.py` | `pytest` |
| 0.12 | 迁移文件 | `grading/pool_grader.py` | `platform/evaluators/pool_grader.py` | `pytest` |
| 0.13 | 迁移文件 | `grading/anti_overfit_wrap.py` | `platform/evaluators/anti_overfit.py` | `pytest` |
| 0.14 | 迁移文件 | `grading/a_plus_grader.py` | `platform/evaluators/a_plus_grader.py` | `pytest` |
| 0.15 | 迁移文件 | `evaluation/full_evaluator.py` | `platform/evaluators/core.py` | `pytest` |
| 0.16 | 迁移文件 | `evaluation/walk_forward.py` | `platform/evaluators/walk_forward.py` | `pytest` |
| 0.17 | 迁移文件 | `evaluation/backtest_runner.py` | 合入 `platform/bridge.py` | `pytest` |
| 0.18 | 迁移文件 | `mining/ga_runner.py` | `platform/miners/ga_runner.py` | `pytest` |
| 0.19 | 迁移文件 | `mining/multi_period_ga.py` | `platform/miners/multi_period_ga.py` | `pytest` |
| 0.20 | 迁移文件 | `registry.py` | `platform/registry/alpha_lab.py` | `pytest` |
| 0.21 | 迁移文件 | `reporting.py` | `platform/reporting/alpha_lab.py` | `pytest` |
| 0.22 | 迁移文件 | `config.py` | 内联到 `evaluators/a_plus_grader.py` + `miners/ga_runner.py` | `pytest` |

**Phase 0 完成后验证**:
```bash
pytest analysis_v2/ml/alpha_lab/tests/  # alpha_lab 测试仍通过
pytest tests/ml_platform/              # platform 测试仍通过
ruff check . && mypy analysis_v2/       # 类型检查
```

### Phase 1: alpha_lab 原始文件变为引用层

**目标**: alpha_lab/ 中的每个 `.py` 只做 re-export，实际实现全在 platform/。

操作：对 alpha_lab 的每个被迁移文件，用引用层替换：

```python
# 例: ml/alpha_lab/evaluation/safe_eval.py → 变为:
"""Expression evaluation — proxied to platform."""
from analysis_v2.ml.platform.primitives.expression import (  # type: ignore  # noqa: F401
    safe_eval_factor,
    safe_eval_series,
    safe_eval_wide,
)
```

| # | alpha_lab 原文件 | 替换内容 |
|---|---|---|
| 1.1 | `data/__init__.py` | 从 `platform/adapters/panel_loader` 和 `platform/components/universe` 和 `platform/primitives/panel_ops` re-export |
| 1.2 | `data/panel_loader.py` | `from analysis_v2.ml.platform.adapters.panel_loader import ...` |
| 1.3 | `data/universe.py` | 引用到 `platform/components/universe` |
| 1.4 | `data/wide_panel.py` | 引用到 `platform/primitives/panel_ops` |
| 1.5 | `evaluation/safe_eval.py` | 引用到 `platform/primitives/expression` |
| 1.6 | `evaluation/full_evaluator.py` | 引用到 `platform/evaluators/core` |
| 1.7 | `evaluation/backtest_runner.py` | 引用到 `platform/bridge` |
| 1.8 | `evaluation/walk_forward.py` | 引用到 `platform/evaluators/walk_forward` |
| 1.9 | `grading/*` (6 files) | 分别引用到 `platform/evaluators/*` |
| 1.10 | `mining/complexity.py` | 引用到 `platform/primitives/expression` |
| 1.11 | `mining/ga_runner.py` | 引用到 `platform/miners/ga_runner` |
| 1.12 | `mining/multi_period_ga.py` | 引用到 `platform/miners/multi_period_ga` |
| 1.13 | `config.py` | 引用到 `platform/evaluators/a_plus_grader` + `platform/miners/ga_runner` |
| 1.14 | `registry.py` | 引用到 `platform/registry/alpha_lab` |
| 1.15 | `reporting.py` | 引用到 `platform/reporting/alpha_lab` |
| 1.16 | `pipeline.py` | 引用到 `platform/scenarios/alpha_lab` |
| 1.17 | `cli.py` | 引用到 `platform/cli_commands/platform_cli` |

**Phase 1 验证**：
```bash
# 所有外部引用仍正常工作
pytest analysis_v2/ml/alpha_lab/tests/   # 通过引用层跑
pytest tests/ml_platform/
ruff check . && mypy analysis_v2/

# 确认无死代码
rg "from analysis_v2.ml.alpha_lab\." -g '*.py' | grep -v "ml.alpha_lab.tests" | grep -v "alpha_lab/__init__"
# 结果应仅为: scripts/debug/*.py 和 alpha_lab/ 内部引用
```

### Phase 2: Component 包装 + ALChampionRegistry 适配

**目标**: 新 platform 目录下，每个核心函数都有对应的 Component 包装，可注册进 PipelineBuilder。

| # | 操作 | 内容 |
|---|---|---|
| 2.1 | 新增 `platform/miners/alpha_lab_component.py` | `GAMiningComponent` (原 `platform/alpha_lab/adapters/ga_mining.py`)，改为引用 `platform/miners/` |
| 2.2 | 新增 `platform/evaluators/alpha_lab_component.py` | `APlusGradingComponent` (原 adapter)，改为引用 `platform/evaluators/` |
| 2.3 | 新增 `platform/primitives/safe_eval_component.py` | `SafeEvalComponent` (原 adapter)，直接引用 `platform/primitives/expression` |
| 2.4 | 新增 `platform/evaluators/walk_forward_component.py` | `WalkForwardComponent` (原 adapter)，改为引用 `platform/evaluators/walk_forward` |
| 2.5 | ALChampionRegistry 适配 | 在 `platform/registry/alpha_lab.py` 基础上，增加 `Component` 包装：`ALChampionRegistryComponent` |

**Phase 2 验证**：
```bash
python -c "
from analysis_v2.ml.platform import (
    GAMiningComponent, APlusGradingComponent,
    SafeEvalComponent, WalkForwardComponent,
)
from analysis_v2.ml.platform.evaluators import a_plus_grader as _
from analysis_v2.ml.platform.miners import ga_runner as _
print('All Component imports OK')
"
```

### Phase 3: 统一 CLI

**目标**: `analysis-v2 alpha-lab <cmd>` 和 `analysis-v2 platform <cmd>` 都可用，后者是推荐入口。

| # | 操作 | 内容 |
|---|---|---|
| 3.1 | 新增 `cli_commands/platform.py` | 注册 `analysis-v2 platform` 子命令，包含 `eval`, `run`, `list`, `backtest`, `mine` |
| 3.2 | 修改 `cli_commands/alpha_lab.py` | 改为引用平台组件 |
| 3.3 | 删除 `ml/alpha_lab/cli.py` 原始 CLI 逻辑 | 所有 CLI 逻辑移到 `cli_commands/platform.py` |
| 3.4 | 更新 `cli_commands/__init__.py` | 同时注册两个入口 |

### Phase 4: 删除上轮桥接层 + alpha_lab 标记 deprecated

| # | 操作 | 内容 |
|---|---|---|
| 4.1 | 删除 `platform/alpha_lab/` 目录 | 所有功能已直接移到 `platform/evaluators/`、`platform/miners/` 等 |
| 4.2 | `alpha_lab/` 目录添加 `DEPRECATED.md` | 说明将来的迁移路径 |
| 4.3 | `alpha_lab/__init__.py` 加 deprecation warning | `warnings.warn("...", DeprecationWarning)` |

---

## 5. 引用层示例

Phase 1 后 alpha_lab 文件长什么样：

```python
# ml/alpha_lab/evaluation/a_plus_grader.py (Phase 1 后)
"""A+ 复合评级 — proxied to platform.evaluators."""
import warnings
warnings.warn(
    "ml.alpha_lab.evaluation.a_plus_grader is deprecated, "
    "use ml.platform.evaluators.a_plus_grader instead",
    DeprecationWarning, stacklevel=2,
)

from analysis_v2.ml.platform.evaluators.a_plus_grader import (  # noqa: F401
    APlusScore,
    grade_a_plus,
)
```

```python
# ml/alpha_lab/pipeline.py (Phase 1 后)
"""alpha_lab pipeline — proxied to platform.scenarios.alpha_lab."""
import warnings
warnings.warn(
    "ml.alpha_lab.pipeline is deprecated, use ml.platform.scenarios instead",
    DeprecationWarning, stacklevel=2,
)

from analysis_v2.ml.platform.scenarios.alpha_lab import (  # noqa: F401
    AlphaLabResult,
    run,
)
```

---

## 6. 目录操作汇总

按阶段列出的总文件变更数：

| 阶段 | 新建文件 | 变更文件 | 删除文件 | 总文件变化 |
|---|---|---|---|---|
| P0 | 18 | 0 | 0 | +18 |
| P1 | 0 | 17 | 0 | 0 (内容替换) |
| P2 | 4 | 0 | 0 | +4 |
| P3 | 1 | 2 | 0 | +1 |
| P4 | 1 | 1 | 1 | +1 |
| **合计** | **24** | **20** | **1** | **+23 net** |

文件数增加是因为引用层和 Component 包装同时存在，最终用户无感知。

---

## 7. 测试策略

| 阶段 | 新测试 | 现有测试 | 覆盖率目标 |
|---|---|---|---|
| P0 | 0 (纯迁移) | `alpha_lab/tests/` 5个 + `tests/ml_platform/` 8个 | 100% 通过 |
| P1 | 0 (引用层) | 同上 | 100% 通过 |
| P2 | 4 (Component 单元测试) | 同上 | 新组件 ≥80% |
| P3 | 1 (CLI 集成测试) | 同上 | CLI 子命令可用 |
| P4 | 0 | 同上 | 无回归 |

关键验证命令：
```bash
# 每阶段后跑
pytest analysis_v2/ml/alpha_lab/tests/ tests/ml_platform/ -v
ruff check analysis_v2/ml/platform/ analysis_v2/ml/alpha_lab/
mypy analysis_v2/ml/platform/ analysis_v2/ml/alpha_lab/

# 集成验证
analysis-v2 alpha-lab list --top 5
analysis-v2 platform eval --expression "rank(close)" --years 2024
```

---

## 8. 风险与回滚方案

| 风险 | 影响 | 缓解 |
|---|---|---|
| alpha_lab 引用层与原始实现行为不一致 | 测试失败 | 每文件迁移后跑原 test file 确认结果不变 |
| `platform/alpha_lab/adapters/` 与新的 `platform/evaluators/` 共存导致引用混乱 | 开发者不知道用哪个 | P4 统一删除旧 bridge 目录 |
| `pipeline.py` 的 400 行顺序逻辑重写为 Scenario 时丢失功能 | 用户管线输出不同 | 先保持 `pipeline.run()` 通过引用层可用，新 Scenario 单独验证输出一致后再切换 |
| mypy strict mode 下引用层 re-export 报错 | `mypy --strict` 失败 | 在引用层加 `# type: ignore` 或 `# noqa: F401` |

**回滚方案**:
- P0 任何一步出错 → `git revert` 新文件，alpha_lab 原始文件不受影响
- P1 出错 → `git checkout` alpha_lab 被替换的原始文件
- P2+ 出错 → `git revert` Component 包装，不影响管线功能

---

## 9. 最终状态（以用户视角）

迁移完成后，用户用法统一：

```python
# 组件方式 (platform 原生)
from analysis_v2.ml.platform import PipelineBuilder, registry
from analysis_v2.ml.platform.miners import GAMiningComponent
from analysis_v2.ml.platform.evaluators import APlusGradingComponent

registry.register(GAMiningComponent())
registry.register(APlusGradingComponent(expression="rank(roc(close,20))"))

builder = PipelineBuilder()
builder.add("ga_mining").add("a_plus_grader")
result_ctx = builder.run(ctx)
```

```bash
# CLI 方式
analysis-v2 platform mine --years 2024,2025
analysis-v2 platform eval --expression "rank(roc(close,20))" --pools HS300,ZZ500
analysis-v2 platform backtest --top-k 10
analysis-v2 platform list --a-plus-only
```

旧的 `analysis-v2 alpha-lab ...` 仍可用，但打印 deprecation warning。

---

## 10. 关键设计决策

| 决策 | 选择 | 理由 |
|---|---|---|
| Component 包装 vs 直接 import | 两者并存 | CLI 用户走直接 import，PipelineBuilder 用户走 Component |
| `ALChampionRegistry` vs `ComponentRegistry` | 保持独立 | 一个存因子冠军数据，一个存运行时组件，概念不同 |
| `safe_eval` 在 `platform/primitives/` 还是 `platform/evaluators/` | `primitives/` | 纯函数，无状态，属于基础算子而非评估流程 |
| `pipeline.py` 重写为 Scenario 还是 Component | Scenario | 整体管线是一个编排逻辑，最适合 YAML 定义 |
| 测试保留在 alpha_lab/tests/ 还是迁移 | 迁移到 `tests/` | 长期 alpha_lab 会消失，测试应移入 `tests/ml_platform/` |
