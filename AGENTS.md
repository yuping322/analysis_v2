# Analysis V2

量化研究框架：因子计算、信号检测、回测、组合优化。

## 技术栈

- Python 3.10+, uv
- 核心: pandas, numpy, scipy, TA-Lib, pyarrow
- 可选: `uv sync --all-extras` 安装全部依赖

## 架构

```
Layer 3  应用层    cli_commands, ml, mining, visualization, scoring
Layer 2  执行层    backtesting, timing_engine, signals, factor_batch
Layer 1  计算层    factors, evaluation, indicators
Layer 0  基础层    core, data, data_download
```

单向依赖：Layer N → Layer N-1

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
├── backtesting/   # 回测、组合优化、风控
├── evaluation/    # 因子评估（IC、FDR、Tear Sheet）
├── factor_batch/  # 批量因子计算（新引擎）
├── mining/        # 遗传算法因子挖掘
├── ml/            # 机器学习（LightGBM、XGBoost）
├── cli_commands/  # CLI 子命令
└── docs/          # 设计文档

根目录
├── data_cache/    # Parquet 数据缓存
├── tests/         # 测试（pytest）
└── output/        # 分析报告输出
```

## 数据存储规范

### 目录结构

```
data_cache/
├── [稳定数据层]           # 正式数据，长期保留，可复用
│   ├── market_data/       # 行情数据（原始）
│   ├── factors/          # 因子计算结果
│   ├── ml_data/          # ML 训练数据
│   ├── ml_models/        # 已训练的模型
│   └── calibration/      # 校准结果
│
├── temp/                # 实验性/临时输出（TEMP_DIR = CACHE_DIR / "temp"）
│   ├── backtest/         # 回测输出
│   ├── evaluation/       # 评估结果
│   ├── reports/          # 报告输出
│   ├── mining/           # 挖掘结果
│   │   ├── ga_batch/     # GA 批次输出
│   │   └── champions/    # 冠军因子
│   ├── audit/            # 审计日志
│   └── ml/               # ML 实验
│       ├── v2/          # v2 版本实验
│       └── v3/          # v3 版本实验
│
└── tmp/                  # 极短期临时文件（进程内用完即删）
```

### 目录分类原则

| 类别 | 目录 | 说明 |
|------|------|------|
| 稳定数据 | `market_data/`, `factors/`, `ml_data/`, `ml_models/`, `calibration/` | 正式数据，长期保留 |
| 回测 | `backtest/` | 策略回测结果 |
| 评估 | `evaluation/` | 因子/信号评估结果 |
| 报告 | `reports/` | 分析报告输出 |
| ML 实验 | `ml/v2/`, `ml/v3/` | 机器学习版本实验 |
| 挖掘 | `mining/` | 遗传算法挖掘结果 |
| 审计 | `audit/` | 流水线审计日志 |

### 路径常量

使用 `core/config.py` 中定义的常量，禁止硬编码路径：

```python
from analysis_v2.core.config import (
    # 稳定数据
    FACTOR_CACHE_DIR, MARKET_DATA_DIR, ML_DATA_DIR, ML_MODELS_DIR,
    # 临时数据
    TEMP_BACKTEST_DIR, TEMP_EVALUATION_DIR, TEMP_REPORTS_DIR,
    TEMP_MINING_DIR, TEMP_AUDIT_DIR,
    TEMP_GA_BATCH_DIR, TEMP_CHAMPIONS_DIR,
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
2. **P3 - 研究挖掘**: `research mine eval` → 复用 eval_and_backtest_factors.py
4. **P4 - ML因子**: `research ga-explore --ml-factors` → 复用 mining_from_ml_factors.py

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
---

## 任务模式（用户问 X 时跑 Y）

> 收到用户自然语言请求时，**先在本节查匹配**，再决定读哪个 `docs/tasks/<name>.md`。

> **因子名映射**：用户说的 MA5 → `qlib_alpha158_MA5`（注册在 factor list 里的实际名）。
> 所有 qlib_alpha158 因子：MA5/MA10/MA20/MA60/VMA5/VMA10/VMA20/WVMA5/WVMA10/WVMA20 均可用。
> 跑 `analysis-v2 factor list` 看完整列表。

| 用户说（典型说法） | 任务模板 |
|---|---|
| "回测 <因子> 在 <池> 上 <起> 到 <止>" | `docs/tasks/backtest.md` |
| "跑一下 <因子> 的分档回测" | `docs/tasks/backtest.md` 场景 A |
| "对比 <A> 和 <B>" | `docs/tasks/backtest.md` 场景 C |
| "用 walkforward 验证 <因子>" | `docs/tasks/backtest.md` 场景 D |
| "评估 <因子> 的 IC/IR" | `docs/tasks/factor_eval.md` 场景 A |
| "<因子> 的预测能力怎么样" | `docs/tasks/factor_eval.md` 场景 A |
| "批量评估这些因子：<列表>" | `docs/tasks/factor_eval.md` 场景 B |
| "对 <A> 和 <B> 做去重" | `docs/tasks/factor_eval.md` 场景 C |
| "生成 <因子> 的 tear sheet" | `docs/tasks/factor_eval.md` 场景 D |
| "挖掘新因子" / "GA 跑一下" | `docs/tasks/factor_mining.md` |
| "训练 ML 因子组合" | `docs/tasks/ml_train.md` |
| "生成周报" / "跑一下日报" | `docs/tasks/report.md` |
| "更新数据" / "同步数据" | `docs/tasks/data_sync.md` |
| 任何命令报错 | `docs/tasks/error_recovery.md` |

**模糊请求的处理**：
- 用户只说"做个分析"但没说哪个因子 / 哪个时间 → 先问 1 个最关键的问题（其他用合理默认）
- 用户给了多个因子但只说"分析" → 默认按 IC 评估（场景 A），跑完再问要不要走批量

---

## 输出约定（强制）

> Claude Code 跑 `analysis-v2` 命令时，**所有结果统一写到下面位置**。

### 路径约定

```
data_cache/temp/<domain>/<run_id>/
```

- `<domain>` ∈ `{data, factor, signal, backtest, timing, research, viz, news, ...}`
- `<run_id>` 由 `RunContext` 自动生成，格式：`<domain>_<cmd>_<时间戳>_<6字符>`
- 例：`data_cache/temp/backtest/backtest_run_ma5-ma20_20260701_143022_a3f2e1/`

### 每个 run 必含 3 个文件

| 文件 | 内容 | 谁读 |
|---|---|---|
| `result.json` | 结构化指标（机器读） | Claude Code 下一步决策 |
| `report.md` | Markdown 报告（人读） | 用户 |
| `manifest.json` | run 元数据（命令、参数、退出码、时间、git SHA） | 审计/复现 |

### stdout 行为

- 主输出走 `report.md` 内容（人类可读）
- 加 `--json` flag 后输出 JSON 到 stdout（Claude Code 优先用这个）
- 进度信息走 stderr（不污染 stdout）

### 退出码

- `0` = 成功
- `1` = 失败（参数错 / 数据缺 / 异常）
- `2` = 部分失败（多任务中部分成功）

---

## 错误处理（强制）

> **先读 `docs/tasks/error_recovery.md`**，不要凭直觉重试。

### 黄金规则

1. **不盲目重试**：同错误最多 2 次，第 3 次必须停下
2. **不要自己改配置**：`.env` / `core/config.py` / `data_cache/` 都不能自动改
3. **不要删数据**：`data_cache/` 是事实来源，只追加不删除
4. **失败必须上报**：完整复制 stderr 给用户

### 何时停下 + 问用户（红线）

- 涉及 `data_cache/market_data/` 修改/删除
- 涉及 `git push --force` / `git reset --hard` / `rm -rf`
- 涉及 `.env` 或密钥
- 涉及修改 `core/config.py` 路径常量
- 第三方库 traceback（vectorbt / numpy / pandas / duckdb）
- API 配额信号

### 重试规则（按错误类型）

| 错误 | 最多重试 | 策略 |
|---|---|---|
| 网络超时 | 3 | 指数退避 5s→15s→45s |
| 数据源 fallback | 2 | 切下一优先级源（`AutoDataSource` 已自动） |
| 参数错 | 0 | 直接报错 |
| OOM | 1 | 缩小 50%（股票池或日期范围） |
| traceback 第三方 | 0 | 报错，上报 |

### 健康检查（任务跑前可跑）

```bash
analysis-v2 data meta               # 数据源健康
analysis-v2 factor list --json | jq 'length'  # 因子数量
ls -lt data_cache/temp/backtest/ | head -5    # 最近 run 健康度
```

## 变更历史

- 2026-07-01 追加 3 章节（任务模式 / 输出约定 / 错误处理），来源 `docs/task_automation_plan_20260701.md` §3.2 / §3.5。配套 7 个任务模板见 `docs/tasks/`。
