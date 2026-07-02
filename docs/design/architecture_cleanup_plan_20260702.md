# 架构清理修复方案（不含 ml/v2/v3/v4）
> **状态**: 活跃 | **类别**: 架构 | **更新**: 2026-07-02

> 日期：2026-07-02
> 范围：`factors` / `factor_batch` / `signals` / `mining` / `evaluation` / `backtesting` / `scoring` / `plugins` / 顶层散文件
> 明确排除：`ml/v2`、`ml/v3`、`ml/v4` 的版本收敛（坑太大，另行规划）

## 实施状态（2026-07-02 更新）

| 阶段 | 状态 | 说明 |
|------|------|------|
| P1 分层倒挂 | ✅ 完成 | 主干先下沉了 `indicators/kernels/`；本分支补齐尾巴：`_panel_context` → `factors/_panel_ctx.py`、`_data_loaders` → `factors/_data_loaders.py`、`cross_sectional` → `factors/cross_sectional_transforms.py`、`get_group_labels` 收入 `_panel_ctx`，并清掉 barra/batch_compute/northbound/news_factors 的 27 处相对导入倒挂。原路径均留 DeprecationWarning shim 一个迭代 |
| P2 表达式收敛 | ✅ 基本完成 | `factors/expression/` 为唯一前端；`ExprEvaluator` 已移出公开导出（numba 后端迁移待 benchmark）；`mining/backtest.py` shim 已删除；`test_unified_evaluator` 的错误 monkeypatch 已修正 |
| P3 评估收敛 | ✅ 完成（主干） | 产物文件已出包；`UnifiedEvaluator` 为公开入口 |
| P4 策略主线 | ✅ 完成 | `backtesting/README.md` 补"因子 → 策略 标准路径"一节 |
| P5 影子模块 | ✅ 完成 | 顶层散文件已 shim 化（主干）；`evaluation` 不再 import `scoring`（主干）；CLAUDE.md 架构图补 `scoring`（L3）；`plugins/_overview.md` 补插件契约 |
| 防回退 | ⏳ 部分 | 主干新增 `tests/test_architecture.py`（scoring→evaluation 公开 API 约束）；import-linter 全量分层契约待引入 |

## 目标

让代码结构与研究主线一一对应，每个概念有**唯一入口**：

```
因子(factors + factor_batch) → 信号(signals) → 因子挖掘(mining)
    → 策略评估(evaluation) → 基于因子构建策略(backtesting)
```

## 现状问题清单（全部经 grep 核实）

| # | 问题 | 证据 | 严重度 |
|---|------|------|--------|
| 1 | 分层倒挂：Layer1 `factors/` 依赖 Layer2 `factor_batch/` | 15 个文件、81 处 `from analysis_v2.factor_batch._group_rolling import ...` | 高 |
| 2 | 三个表达式求值器并存 | `factors/expression/evaluator.py`(660 行，主力)、`factor_batch/expr_evaluator.py`(361 行，包外无消费者)、`core/expr_eval.py`(120 行) | 高 |
| 3 | 评估器入口分裂 | `evaluation/full_evaluator.py`、`fast_batch_evaluator.py`、`composite/evaluation.py`、`unified.py` 并列；`ml/alpha_lab/evaluation/full_evaluator.py` 又一份 | 中 |
| 4 | 包内混入产物文件 | `evaluation/` 下有 `20260702_7_1_vs_6_30.md`、`block_dt_sparse_analysis_20260702.md`、`family_map.json` 等报告/数据 | 中 |
| 5 | 影子模块定位不明 | `scoring/`(38 文件) 只被 `evaluation/__init__.py` 引用；`plugins/`(16 个编号实验目录) 与 factors/mining 契约不清 | 中 |
| 6 | 顶层散文件无归属 | `analysis_v2/calibration.py`、`calibration_drift.py`、`thresholds.py`，仅被 `evaluation/gates/calibration_gate.py` 引用 | 低 |
| 7 | 死代码/僵尸导出 | `factor_batch.ExprEvaluator` 除自身 tests 外无任何消费者；`mining/backtest.py` 已退化为 7 行 shim | 低 |

已核实**不是**问题的（避免误伤）：

- `factors/`、`signals/` 对上层（backtesting/mining/ml）**零**反向依赖，单向分层骨架完好。
- `ml/bridge_backtest.py` 是合法桥接（复用 `backtesting/statistical_tests`、`risk_decomp` 等），不是重复实现。
- `evaluation/cli/` 是被 `cli_commands/factor/` 消费的库层，不是重复 CLI 入口。

---

## 修复方案

### P1 修复分层倒挂（factors ↛ factor_batch）

**问题本质**：`factor_batch/_group_rolling.py`（约 25 个 numba rolling 内核：`rolling_mean/std/corr/rsi/macd/...`、`group_shift_n` 等）和 `_cross_sectional_kernels.py` 是**纯计算原语**，与"批量执行引擎"职责无关，却被放在 Layer2，导致 Layer1 反向依赖。

**做法**：把计算原语下沉到 Layer1，新建 `indicators/kernels/`：

```
indicators/kernels/
├── __init__.py
├── group_rolling.py          # 原 factor_batch/_group_rolling.py
├── cross_sectional.py        # 原 factor_batch/_cross_sectional_kernels.py
└── financial_ops.py          # 原 factor_batch/_financial_ops.py（若同为纯函数，一并下沉）
```

步骤：
1. `git mv` 三个文件到 `indicators/kernels/`，去掉下划线前缀（变为公开 API）。
2. 原路径保留一行 shim：`from analysis_v2.indicators.kernels.group_rolling import *  # noqa`，加 DeprecationWarning，一个迭代后删除。
3. 批量改写 `factors/` 里 81 处 import（15 个文件，sed 可完成）。
4. `factor_batch/` 内部 import 同步改写。

验证：
```bash
# 倒挂归零
grep -rn "from analysis_v2.factor_batch" analysis_v2/factors analysis_v2/indicators  # 期望 0 行
pytest -v -m "not slow" && ruff check . && mypy analysis_v2/
```

风险：低。纯移动 + import 改写，无行为变更；numba 内核无状态。

### P2 表达式引擎收敛（3 → 1 前端 + 明确后端）

**目标格局**：`factors/expression/` 是唯一表达式**前端**（解析、安全检查、函数注册表）；后端可以有多个执行策略，但都从前端进。

| 现状 | 处置 |
|------|------|
| `factors/expression/evaluator.py` | **保留**，作为唯一前端（已被 mining、evaluation、cli_commands 等 18 处消费） |
| `factor_batch/expr_evaluator.py` | 包外无消费者。两选一：(a) 若 numba 内核链有性能价值 → 重构为 `factors/expression/` 的可选 backend（`engine="numba"`）；(b) 若 benchmark 无明显优势 → 直接删除。先跑 benchmark 再定 |
| `core/expr_eval.py` | 保留在 L0（docstring 已说明是从 mining 下沉的纯工具），但在 `factors/expression/__init__.py` re-export，让使用方只认一个命名空间；`mining/backtest.py` 这个 7 行 shim 顺手删除，调用方直接 import `core.expr_eval` |

验证：
```bash
grep -rn "expr_evaluator" analysis_v2 --include='*.py' | grep -v tests  # 期望只剩 factors/expression 或归零
pytest analysis_v2/tests/test_unified_evaluator.py -v
```

风险：中。删除前必须先确认 `factor_batch/pipeline.py`、`batch_engine.py` 确实不经过 `ExprEvaluator`（当前 grep 显示不经过，但要跑一次 `analysis-v2 factor-batch` 全流程冒烟确认）。

### P3 评估入口收敛 + 产物出包

1. **入口**：以 `evaluation/unified.py::UnifiedEvaluator` 为唯一公开入口（`cli_commands/evaluation.py` 已在用它）。`full_evaluator.py`、`fast_batch_evaluator.py`、`composite/evaluation.py` 降级为内部实现：
   - 从 `evaluation/__init__.py` 的公开导出中移除；
   - 文件加模块级 docstring 注明 "internal, use UnifiedEvaluator"；
   - 不改文件内容本身（避免大改），只收窄公开面。
2. **产物出包**：`evaluation/` 下的 `*.md` 报告移到 `docs/`（或直接删除过期的）；`family_map.json` 移到 `data_cache/`（配套改 `family_map.py` 的加载路径，用 `core/config.py` 常量）。
3. `ml/alpha_lab/evaluation/full_evaluator.py` 属于 ml 范围，本期**不动**，只在其文件头加 TODO 标注指向 UnifiedEvaluator。

验证：
```bash
find analysis_v2/evaluation -maxdepth 1 -name '*.md' -o -name '*.json'  # 期望 0
pytest analysis_v2/tests/ -k "eval" -v
```

风险：低-中。`family_map.json` 路径变更需检查所有加载点。

### P4 "基于因子构建策略"主线立牌坊

`backtesting/` 内容本身不重复（engine/framework/runner 分别是单因子回测、框架、执行器），问题是**没有明确的策略构建 facade**。做法克制，不重构：

1. 在 `backtesting/__init__.py` 明确公开面：`single_factor_backtest`、`FactorStrategy`（factor_strategy.py）、`BacktestFramework`、`BacktestRunner`，其余保持内部。
2. 在 `backtesting/README.md` 补一节 "因子 → 策略 的标准路径"：`factors 产出面板 → evaluation 出证书 → backtesting.factor_strategy 构建 → runner 执行`，并注明 `evaluation/evaluation_backtest_bridge.py`、`ml/bridge_backtest.py` 是桥接层、不得复制回测逻辑。

风险：几乎为零（文档 + `__init__` 导出整理）。

### P5 影子模块归置 + 顶层散文件

1. **`scoring/`**：与"5 概念主线"正交（fund/etf/crowding 是应用层打分）。不合并进 evaluation（38 个文件硬塞会更乱），而是**明确定位为 Layer3 应用层**：在 CLAUDE.md 架构图补上 `scoring`；解除 `evaluation/__init__.py` 对它的 import（L1 不应引 L3，这是又一处潜在倒挂）。
2. **`plugins/`**：`factors/base.py::FactorRegistry.auto_discover` 默认扫描它，说明它是**因子插件目录**而非随意实验区。处置：在 `plugins/_overview.md` 基础上补一份契约说明（插件必须暴露什么接口）；编号目录（01~16）中确认无人加载的移入 `plugins/_experimental/` 或归档。
3. **顶层散文件**：`calibration.py`、`calibration_drift.py`、`thresholds.py` 仅被 `evaluation/gates/calibration_gate.py` 引用 → `git mv` 到 `evaluation/`（或 `evaluation/gates/` 同级），原路径留 shim 一个迭代。

验证：
```bash
ls analysis_v2/*.py                     # 期望仅剩 __init__.py, cli.py
grep -rn "analysis_v2.scoring" analysis_v2/evaluation/  # 期望 0
```

风险：低。

---

## 实施顺序与工作量

| 阶段 | 依赖 | 预估 | 一句话验收 |
|------|------|------|-----------|
| P1 分层倒挂 | 无 | 0.5~1 天 | `factors/` 不再 import `factor_batch` |
| P5 散文件/影子模块 | 无（可与 P1 并行） | 0.5 天 | 顶层只剩 `__init__.py`/`cli.py`；evaluation 不 import scoring |
| P2 表达式收敛 | P1（内核先下沉） | 1~2 天（含 benchmark） | 全仓只有一个表达式前端 |
| P3 评估收敛 | 无 | 0.5~1 天 | UnifiedEvaluator 唯一公开入口，包内无 md/json 产物 |
| P4 策略主线 | P3 | 0.5 天 | README + `__init__` 公开面明确 |

## 防回退（长期护栏）

建议引入 [import-linter](https://import-linter.readthedocs.io/)，把分层契约写进 CI：

```toml
# pyproject.toml
[tool.importlinter]
root_package = "analysis_v2"

[[tool.importlinter.contracts]]
name = "layered architecture"
type = "layers"
layers = [
    "analysis_v2.cli_commands | analysis_v2.ml | analysis_v2.mining | analysis_v2.visualization | analysis_v2.scoring",
    "analysis_v2.backtesting | analysis_v2.timing_engine | analysis_v2.signals | analysis_v2.factor_batch",
    "analysis_v2.factors | analysis_v2.evaluation | analysis_v2.indicators",
    "analysis_v2.core | analysis_v2.data | analysis_v2.data_download",
]
```

（`ml/` 大概率先跑不过契约——可先用 `ignore_imports` 豁免，等 ml 收敛后再收紧。）

## 每阶段统一验收命令

```bash
pytest -v -m "not slow"
ruff check . && ruff format --check .
mypy analysis_v2/
lint-imports   # 引入 import-linter 后
```
