# Analysis V2

量化研究框架：因子计算、信号检测、回测、组合优化。

## 技术栈

- Python 3.10+, uv
- 核心: pandas, numpy, scipy, TA-Lib, pyarrow
- 可选: `uv sync --all-extras` 安装全部依赖

## 架构

```
Layer 3   应用层    cli_commands, ml, scoring, visualization
Layer 2.5 策略层    strategies（策略定义/注册/模板的唯一家，可调用 backtesting 自跑回测）
Layer 2   执行层    backtesting, timing_engine, signals, factor_batch
Layer 1   计算层    factors（含 factors/combine —— 因子合成唯一家）, evaluation, indicators
Layer 0   基础层    core, data, data_download

仓库根另有 portfolio_lab/（与 analysis_v2 平行，非本项目发布产物）：
组合优化 / 风险模型 / 因子归因的暂存包，待迁出独立项目（ADR-0014）
```

**项目定位（ADR-0014）**：单策略研究平台。四步——因子 → 分数 → 权重 → 收益，
产物是一张权重表 + 一份绩效数字，对外形态是"一组参数 → 一行结果"
（`analysis-v2 strategy eval`）。组合优化、多策略配权、实盘下单/风控**不在范围内**。

单向依赖：Layer N → Layer N-1（详见 ADR-0003）。七条硬规则：

1. `backtesting/` 不得 import `analysis_v2.strategies` 或 `analysis_v2.ml`
2. `strategies/` 不得 import `analysis_v2.ml`（组件协议在 `core/component.py`，
   横截面算子在 `factors/cross_section_ops.py`，均可直接使用）
3. `strategies/` 与 `ml/` **零耦合**（ADR-0009）：策略不 import ml，也不接收
   ML 分数面板（`StrategyContext` 无 `ml_score_panel` 字段）。ml 是独立旁挂
   包（分数工厂），其产物 ScorePanel/Weights 以文件落盘
   （`ml.export_weights` → `data_cache/ml_data/`），由使用者**手动搬运**进
   主链（`backtesting.execute_weights`）——不存在连接两者的代码路径
4. `ml/` 不得自带执行核心——建仓（选股/调仓频率/止损覆盖层等）可以在 ml 侧
   实现，但收益/turnover/成本/指标计算必须委托给
   `backtesting/strategy_runner.py::execute_weights`（唯一执行原语，
   `run_strategy_backtest` 是其薄壳），不得重新实现同一套数学
   （见 ADR-0005；`tests/test_architecture.py::
   test_ml_backtest_components_delegate_execution_core` 强制执行）
5. `analysis_v2/` 不得 import `portfolio_lab/`（ADR-0014）。组合优化 / 风险模型 /
   因子归因已整体移出主链到平行包 `portfolio_lab/`，等待迁出独立项目。
   依赖方向单向：`portfolio_lab → analysis_v2` 合法（它是因子平台的消费方，
   与 qsearch 同构），反向禁止（`tests/test_architecture.py::
   test_no_portfolio_lab_import` 强制）
6. **因子合成只有一家**：`factors/combine/`（ADR-0014）。任何新增合成算法只能
   注册进它的 registry，不得在 `strategies/` / `backtesting/` / `ml/` 内另起
   实现（`tests/test_architecture.py::test_combine_is_layer1_pure` +
   `test_no_second_factor_combine_implementation` 强制）
7. `analysis_v2/` 不得 import 独立的 qsearch 项目（因子发现/挖掘现在是
   qsearch 的职责，两者只通过 `analysis_v2/api/`（门面）+ 因子文件契约
   （见 `docs/reference/factor_file_contract.md`）通信，禁止 Python 级
   耦合；见 ADR-0006、`tests/test_architecture.py::test_no_qsearch_import`
   和 `test_no_mining_module`）。GA 挖掘/alpha-lab 管道已于 2026-07-17 退役，
   历史代码见 git tag `pre-mining-retirement`

## 目录

```
analysis_v2/
├── core/          # 配置、类型定义、存储（Parquet/DuckDB）
├── data/          # 数据源路由、适配器、缓存（akshare, tushare, baostock 等）
├── data_download/ # 离线数据下载与存储
├── indicators/    # 技术指标（MA, MACD, RSI 等，纯函数）
├── factors/       # 因子 + 表达式引擎（factors/expression/）
├── signals/       # 信号检测（金叉死叉、背离、RSRS 等）
├── timing_engine/ # 择时引擎
├── backtesting/   # 回测引擎、组合优化、风控（不含策略定义）
│                  # 统一成本假设见 backtesting/cost_model.py::DEFAULT_COSTS；
│                  # 唯一执行核心 backtesting/strategy_runner.py::run_strategy_backtest
│                  # （接收 weights 矩阵，算收益/成本/指标）；
│                  # factor_strategy.py::run_factor_strategy_backtest 是单因子建仓层，
│                  # 内部委托给 run_strategy_backtest，不是第二条执行路径
├── strategies/    # 策略唯一家：base/templates/registry + legacy/production/composite/regime
│                  # 全部策略只在此注册（ALL_STRATEGIES），无仓库根目录平行版本（ADR-0004）
├── evaluation/    # 因子评估（IC、FDR、Tear Sheet）
├── factor_batch/  # 批量因子计算（新引擎）
├── ml/            # 机器学习（LightGBM、XGBoost）
├── scoring/       # 投资评分（ETF / 主动基金 / 组合 / 拥挤度）
├── attribution/   # 收益归因
├── api/           # 统一 API 层（do / quick_eval / evaluate_factors 等），同时是
│                  # 面向外部消费方（qsearch 等）的稳定门面——唯一允许被外部
│                  # import 的模块；见 ADR-0006、
│                  # docs/design/foundation_consolidation_plan_20260717.md
├── cli_commands/  # CLI 子命令
└── docs/          # 文档
    ├── reference/ # 知识/参考（系统全景、信号架构、数据字典等）
    ├── design/    # 设计文档（仍有后续工作）
    ├── plans/     # 路线图 & 执行计划
    ├── tasks/     # Claude agent playbooks（7 个任务模板）
    └── adr/       # 架构决策记录

根目录
├── data_cache/    # Parquet 数据缓存
├── tests/         # 测试（pytest）
└── output/        # 分析报告输出
```

## 数据存储规范

### 目录结构

```
data_cache/
├── market_data/       # 行情数据（原始）
├── factors/          # 因子计算结果
├── ml_data/          # ML 训练数据
├── ml_models/        # 已训练的模型
├── calibration/      # 校准结果
├── temp/             # 实验性/临时输出
│   ├── backtest/     # 回测输出
│   ├── evaluation/   # 评估结果
│   ├── reports/      # 报告输出
│   ├── mining/       # discover-groups 因子组发现管道输出（GA 挖掘已退役，见 ADR-0006）
│   ├── audit/        # 审计日志
│   └── ml/           # ML 实验
│       ├── v2/       # v2 版本实验
│       └── v3/       # v3 版本实验
└── tmp/              # 极短期临时文件（进程内用完即删）
```

### 目录分类原则

| 类别 | 目录 | 说明 |
|------|------|------|
| 稳定数据 | `market_data/`, `factors/`, `ml_data/`, `ml_models/`, `calibration/` | 正式数据，长期保留 |
| 回测 | `temp/backtest/` | 策略回测结果 |
| 评估 | `temp/evaluation/` | 因子/信号评估结果 |
| 报告 | `temp/reports/` | 分析报告输出 |
| ML 实验 | `temp/ml/v2/`, `temp/ml/v3/` | 机器学习版本实验 |
| 因子组发现 | `temp/mining/` | `eval discover-groups` 管道输出 |
| 审计 | `temp/audit/` | 流水线审计日志 |

### 路径常量

使用 `core/config.py` 中定义的常量，禁止硬编码路径：

```python
from analysis_v2.core.config import (
    # 稳定数据
    FACTOR_CACHE_DIR, MARKET_DATA_DIR, ML_DATA_DIR, ML_MODELS_DIR,
    # 临时数据
    TEMP_BACKTEST_DIR, TEMP_EVALUATION_DIR, TEMP_REPORTS_DIR,
    TEMP_MINING_DIR, TEMP_AUDIT_DIR,
    TEMP_ML_V2_DIR, TEMP_ML_V3_DIR,
)
```

## 脚本开发规范

1. **优先使用 CLI 命令**：任何新功能先检查 `analysis_v2/cli_commands/` 是否有现成命令可用，有就直接用
2. **没有再写脚本**：CLI 命令不能满足时再开发独立脚本
3. **区分脚本类型**：
   - **一次性脚本**：用完即删，不要提交到仓库
   - **长期脚本**：评估是否应合入 `analysis_v2/cli_commands/` 作为正式子命令
4. **日志写入 logs/**：不要把日志文件放到项目根目录下
5. **根目录写入需确认**：任何在项目根目录创建/修改文件的操作都需要先征求用户同意

## 常用命令

```bash
uv sync                      # 安装依赖
pytest -v                    # 运行测试
pytest -v -m "not slow"      # 跳过慢速测试
ruff check . && ruff format . # lint + 格式化
mypy analysis_v2/            # 类型检查

analysis-v2 --help           # CLI
```

### 数据同步

```bash
# 预览下载计划
analysis-v2 data sync --dry-run

# 同步每日数据（行情、指数、ETF）
analysis-v2 data sync daily

# 同步批量数据（财务、宏观）
analysis-v2 data sync bulk

# 同步全部数据
analysis-v2 data sync all
```

## 开发规范

- ruff（line-length: 88）
- mypy strict mode
- pre-commit: `ruff format . && ruff check . --fix && mypy analysis_v2/`

## Scripts 治理规范

### scripts/ 目录定位

**长期维护的脚本** 统一放在项目根目录 `scripts/`：
```
scripts/
├── data/       # 数据处理脚本
├── debug/      # 调试用临时脚本（用完即删）
└── migrate/    # 数据迁移脚本
```

### 脚本分类与生命周期

| 类型 | 存放位置 | 提交规范 |
|------|----------|----------|
| 临时调试脚本 | `scripts/debug/` | 完成后删除，不提交 |
| 一次性数据处理 | `scripts/` | 完成后评估是否保留 |
| 长期可复用脚本 | `scripts/` | 需添加 docstring、类型注解 |
| CLI级别的功能 | `analysis_v2/cli_commands/` | 优先考虑合入CLI |

### 脚本评审标准（长期脚本保留条件）

1. 有明确的使用场景和文档
2. 被多个地方引用或可复用
3. 无副作用或副作用可控
4. 通过 ruff + mypy 检查

### 脚本命名规范

```
backfill_*.py     # 数据补全类
eval_*.py         # 评估类
fix_*.py          # 数据修复类
compute_*.py      # 计算类
test_*.py         # 测试类（临时）
```

### 迁移到CLI的优先级

当 `scripts/` 中的脚本需要复用时，按以下优先级迁移：

1. **P1 - 数据管理**: `data backfill` → 复用 backfill_missing_columns.py

## 环境变量

```bash
cp .env.example .env
# 变量前缀 ANALYSIS_（在 config.py 中定义）
# 例如: ANALYSIS_LOG_LEVEL=DEBUG
```

## Behavioral Guidelines

### 1. Think Before Coding

- State assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them — don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 2. Simplicity First

Minimum code that solves the problem. Nothing speculative:
- No features beyond what was asked.
- No abstractions for single-use code.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

### 3. Surgical Changes

Touch only what you must. Clean up only your own mess:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- When your changes create orphans, remove imports/variables/functions that YOUR changes made unused. Don't remove pre-existing dead code unless asked.
- Every changed line should trace directly to the user's request.

### 4. Goal-Driven Execution

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:

```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```