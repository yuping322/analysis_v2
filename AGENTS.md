> **DEPRECATED / READ-ONLY REFERENCE（逐步退役）**：本仓库已进入逐步退役与只读冷库阶段，不再新增功能、因子或策略。新工作统一在主干栈进行：`quant-data-platform` (`qdata`)、`quant-core`、`factor-evaluation`、`factor-compute`、`strategy-builder`、`strategy-evaluation`、`alpha-governor`、`factor-portfolio-engine`、`short-alpha-admission`。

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
├── factors/       # **因子实现唯一位置**（含表达式引擎 factors/expression/）
│                  # 所有新增因子定义必须放在此目录，禁止在 ml/ 或其子目录下定义因子
├── signals/       # 信号检测（金叉死叉、背离、RSRS 等）
├── timing_engine/ # 择时引擎
├── backtesting/   # 回测、组合优化、风控
├── evaluation/    # 因子评估（IC、FDR、Tear Sheet）~44k行/189文件
├── factor_batch/  # 批量因子计算（新引擎）
# ── mining 已整合至 ml/ + cli_commands/mine.py
├── ml/            # 机器学习（LightGBM、XGBoost）
├── scoring/       # 投资评分（ETF / 主动基金 / 组合 / 拥挤度）
├── strategies/    # 策略唯一家：base/templates/registry + legacy/production/composite/regime
│                  # 全部策略只在此注册（ALL_STRATEGIES），无仓库根目录平行版本（ADR-0004）
├── attribution/   # 收益归因
├── visualization/ # 图表、报告生成、绘图（matplotlib/plotly）
├── api/           # 统一 API 层（do / list_presets / quick_eval / evaluate_factors 等）
├── cli_commands/  # CLI 子命令
└── docs/          # 设计文档
    ├── reference/ # 知识/参考
    ├── design/    # 设计文档
    ├── plans/     # 路线图 & 执行计划
    ├── tasks/     # Claude agent playbooks
    └── adr/       # 架构决策记录（含 0003 策略层统一、0005 执行核心合并）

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
analysis-v2 doctor <脚本路径> # 脚本反模式检查
analysis-v2 task create <模板> # 从模板生成脚本
```

### 数据同步

```bash
# 预览下载计划
analysis-v2 data sync --dry-run

# 同步每日数据（行情、指数、ETF）
analysis-v2 data sync daily

# 同步批量数据（财务、宏观）
analysis-v2 data sync bulk

# 同步基金元数据（季频，不自带每日跑）
analysis-v2 data sync funds

# 同步新闻情感数据（按需）
analysis-v2 data sync news

# 同步全部数据
analysis-v2 data sync all
analysis-v2 data field --help          # 字段契约体检子命令族
```

### 字段契约体检（`data field`，read-only）

> **定位**：对应 5 项准则的第 4 项"如何验证字段是可用的"。
> 此命令族**只读**——除了打印和 stdout 啥都不写。专门为"新增字段前要不要踩坑"提供一张体检表。

```bash
analysis-v2 data field list                         # 全表注册字段（109 张表 / 466 列）
analysis-v2 data field list -t stock_daily          # 单表字段
analysis-v2 data field list --json                  # JSON 给 agent 用
analysis-v2 data field audit                        # schema ↔ 别名表 覆盖率体检
                                                   #   - critical: 主键列被别名（破坏 PK 契约）
                                                   #   - warning:  死别名（schema 没用到的别名 target）
                                                   #   - info:     schema 列未注册别名（多数情况 OK）
analysis-v2 data field cross-check                  # 找出"未受别名保护"的字段（契约脆弱点）
analysis-v2 data field docs-check                   # .md 映射文档是否引用了 schema/alias 之外的 token
analysis-v2 data field plan -t stock_daily --add pe_ttm_with_industry:float64  # 预览新增字段
```

实现位置：[analysis_v2/cli_commands/field_cmds.py](analysis_v2/cli_commands/field_cmds.py)。
注册位置：`data.py::register()` 末尾，`_register_field(sub)` 紧跟 `_register_audit(sub)`。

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
2. **P2 - 研究挖掘**: `research mine eval` → 复用 eval_and_backtest_factors.py
3. **P3 - ML因子**: `research ga-explore --ml-factors` → 复用 mining_from_ml_factors.py

## 统一 API 层 (analysis_v2.api)

> 新写脚本或 agent 编排任务时，优先使用 `analysis_v2.api` 而非直接调用 CLI 子进程或下层模块。

### 使用优先级

**API > CLI 命令 > 独立脚本**

当需要从代码中访问框架功能时，按以下顺序选择：

1. **`analysis_v2.api`** — 最优先。模块内 import，返回 Python 对象
2. **`analysis-v2 <cmd>` (CLI)** — 需要人机交互或复杂参数组合时
3. **直接 import 下层模块** — 仅 API 和 CLI 都不满足时

### 公开函数

| 函数 | 参数 | 返回 | 说明 |
|------|------|------|------|
| `do()`（统一入口） | `task, **kwargs` | `Any` | 自动路由：`do("assess_market")` / `do("factor_availability")` / `do("eval_ic")` |
| `list_presets()` | — | `dict[str, list[str]]` | 可用预设（4d/8d/15d）及维度 |
| `list_dimensions()` | — | `list[str]` | 所有注册维度名 |
| `factor_availability()` | `start, end` | `dict[str, dict[str, bool]]` | 因子可用性检查（轻量列名扫描，每因子是否可用） |
| `load_factors()` | `dims, start, end` | `dict[str, dict[str, DataFrame]]` | 加载缓存因子面板 |
| `load_market_data()` | `start, end` | `dict[str, DataFrame]` | 加载 OHLCV 原始数据 |
| `quick_eval()` | `factors, start, end, min_dates` | `DataFrame` | 快速因子 IC 评估（默认 min_dates=10，自适应放松） |
| `evaluate_factors()` | `factor_panels, close_panel, min_dates` | `dict` | 全面因子评估（用时价，非收益率） |
| `run_assessment()` | `preset, mode` | `dict` | 市场评估（等同 CLI `assess-run`） |
| `compute_factors()` | `symbols, start, end, categories` | `dict[str, Any]` | 使用 factor_batch 管道计算因子 |
| `custom_factor()` | `formula, name, start, end, overwrite` | `DataFrame` | 自定义因子表达式并缓存 |
| `neutralize()` | `factor, by, start, end` | `DataFrame` | 行业中性化 |
| `walkforward()` | `factor, train_start, train_end, test_start, test_end` | `dict` | walkforward 评估 |
| `data_quality()` | `start, end, factors` | `dict` | 因子/数据完整性检查 |
| `group_returns()` | `factor, returns, start, end, n_groups` | `DataFrame` | 分组收益分析 |


### 参考脚本

`scripts/_reference_script_eval.py` 演示了所有 API 函数的用法：

```bash
uv run python3 scripts/_reference_script_eval.py
```

### 注意

- API 函数会缓存导入结果，多次调用不会重复加载
- 数据加载类函数（load_factors, load_market_data, quick_eval）需读 Parquet 文件，首次调用可能较慢
- 轻量级函数（list_presets, factor_availability）响应时间 < 1s
- 参考脚本 `scripts/_reference_script_eval.py` 以 `python3 scripts/_reference_script_eval.py` 直接运行，无 pytest mark；长操作（quick_eval, evaluate_factors）首次调用可能耗时数十秒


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
> 完整索引与目录规约见 `docs/tasks/README.md`；
> 跑任何手册前先读 `docs/tasks/_common.md`（输出约定 / 后台任务 / **并发红线**）。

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
| "现在什么情况" / "看下状态" / "数据到哪天了" / "有哪些因子" | `docs/tasks/state_check.md`（只读，是另外两本的前置） |
| "跑今天的例行" / "走一遍完整流程" / "daily" | `docs/tasks/daily_routine.md`（编排在文档里，**没有** `analysis-v2 daily` 命令） |
| "找个新因子" / "试试这个表达式" / "做个新策略" | `docs/tasks/research_loop.md`（筛选→定证→回流→上线七步） |
| "训练 ML 因子组合" | `docs/tasks/ml_train.md` |
| "生成周报" / "跑一下日报" | `docs/tasks/report.md`（⚠️ 无统一报告入口，按场景组合） |
| "更新数据" / "同步数据" | `docs/tasks/data_sync.md` |
| "新增策略" / "注册策略" | `docs/tasks/add_strategy.md` |
| "审查数据层有没有 bug" | `docs/tasks/data_pipeline_audit.md` |
| 任何命令报错 | `docs/tasks/error_recovery.md` |
| "挖掘新因子" / "GA 跑一下" | ⛔ **已退役**（2026-07-17，ADR-0006）。因子发现现在是 qsearch 的职责；仓库内近似能力：`analysis-v2 eval discover-groups` / `factor composite` / `research pipeline`。手册存档在 `docs/archive/task-factor_mining-retired.md` |
| "事件挖掘" / "规则引擎" | ⚠️ **核心已实做 (10/10 规则)**；CLI 5 子命令未注册，见 `docs/design/task-event_mining-draft.md` |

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

## 脚本开发入口（强制）

> **写新脚本或任务模板之前，先从这里找入口。**
> 所有分析层脚本统一使用以下 API 读取数据、计算评估。禁止直接 `pd.read_parquet` 遍历分区。

### 统一数据入口（FactorCache）

```python
from analysis_v2.core import FactorCache

cache = FactorCache()

# 已有因子（已在 data_cache/factors/ 中的几百个因子）
pb = cache.get("pb_ratio", "2025-01-01", "2026-07-01")                # → DataFrame(date×symbol)
factors = cache.get_many(["pb_ratio", "pe_ratio"], ...)                # → dict or MultiIndex DataFrame
factors, returns = cache.with_returns(["pb_ratio"], ...)                # → (dict, returns_panel) 已对齐

# 行情面板（OHLCV + 量价，不用再手动遍历 date 分区）
ohlcv = cache.load_market_panel("2025-01-01", "2026-07-01")            # → {column: DataFrame(date×symbol)}
close = ohlcv["close"]

# Meta 数据（估值 / 行业 / 等）
val = cache.load_meta_panel("stock_valuation", "2026-06-01", "2026-07-01")  # → {date: DataFrame}
ind = cache.load_meta_panel("industry")                                     # → DataFrame（快照）

cache.list_available("2025-01-01", "2026-07-01")    # 列出可用因子
cache.availability(["pb_ratio"], ...)               # 可用性详情
```

### 统一评估入口（FactorEval）

```python
from analysis_v2.evaluation.unified import FactorEval

eval = FactorEval()

ic = eval.ic(factor_panel, returns_panel)               # → 截面 IC 序列
summary = eval.ic_summary(ic)                           # → {mean_ic, ir, t_stat, p_value, ...}
ir = eval.ir(ic, window=60)                             # → 滚动 IR
ls = eval.long_short(factor, returns)                   # → long-short 日收益
grp = eval.group_returns(factor, returns, n_groups=5)   # → 分组收益表
sig = eval.significance(ls_returns)                     # → t 检验 + FDR
quality = eval.quality(factor)                          # → {coverage, nan_ratio, ...}
```

### 完整脚本模板

完整参考脚本见 `scripts/_reference_script_eval.py`，包含从数据加载到评估报告的全流程。


## 事件驱动数据按需实时拉

> **核心约定**：以下 12 类事件型数据**默认不再每日同步到本地缓存**，按需实时拉取：
> `limit_up_pool`、`limit_down_pool`、`call_auction`、`block_deal_summary`、
> `block_trade`、`fund_portfolio`、`dragon_tiger`、`dragon_tiger_detail`、
> `market_spot`、`industry_daily`、`eco_calendar`、`esg_rating`。
>
> **理由**：低频使用 + 时效性高，本地缓存价值低；改用实时 API 按需拉，避免 daily sync
> 在这些表上的 ~260 MB / 天 上的浪费。

### 三种拉取方式

**方式 1 — CLI（最直接）**
```bash
analysis-v2 data event --list                              # 列出支持表（12 张）
analysis-v2 data event dragon_tiger --date 2026-07-08     # 单表单日
analysis-v2 data event limit_up_pool --date 2026-07-08 --write-cache
analysis-v2 data event block_trade --date 2026-07-08      # 大宗交易明细
analysis-v2 data event call_auction --symbol 000001.SZ --date 2026-07-08
analysis-v2 data event industry_daily --industry-name 计算机设备 --date 2026-07-08
```

**方式 2 — 主 API（脚本里用）**
```python
from analysis_v2.api import fetch_event, list_event_tables, do
print(list_event_tables())                            # 12 张表
df = fetch_event("dragon_tiger", date="2026-07-08")
df = fetch_event("limit_up_pool", date="2026-07-08", write_cache=True)
df = fetch_event("block_trade", date="2026-07-08")
df = do("fetch_event", table="eco_calendar")
```

**方式 3 — 模块级 helper**
```python
from analysis_v2.data.event_live import EventLive, fetch, supported_tables
live = EventLive()
df = live.dragon_tiger("2026-07-08")           # 内存数据
df = live.fund_portfolio("110011.OF")           # 基金持仓（季频）
df = fetch("market_spot", date="2026-07-08", write_cache=True)
```

### 默认行为

- 默认 **不写本地缓存**（`write_cache=False`），数据仅在内存中返回
- 加 `--write-cache` / `write_cache=True` 时按 `data_cache/market_data/daily/<table>/date=<date>/data.parquet` 路径落本地
- 网络无数据 / token 缺失：`fetch_event()` 返回空 DataFrame；CLI 报 `No data` 并 exit 1
- 未知表：CLI 返回 `Error: 未知表 'xxx'`，Python 抛 `ValueError`
- 12/12 表全部已注册到 `AutoDataSource._ROUTER_CATEGORY`（含 `get_block_trade`），配置 Tushare/AKShare token 后即拉

### 下游兼容

- 现有 `factors/defense_event.py` / `signals/smart_money.py` / `timing_engine/*` 等下游代码继续读本地旧缓存（不删）
- 新增需求走 `fetch_event()` / `EventLive`，**禁止** `pd.read_parquet("data_cache/.../dragon_tiger")`
- 历史任务（factor pipeline）若依赖本地缓存缺失，调用 `EventLive().fetch(...)` 补取即可

### 显式批量同步（如果确实需要落全量本地）

```bash
analysis-v2 data sync event              # 拉全部 12 张 event 表到本地
```

PLANS 中已注册：`daily` / `bulk` / `event` / `ondemand`(别名) / `all` / `concepts`。

## 变更历史

- 2026-07-31 **数据 schema 一致性 9 项批量修复 + adapter 字段映射加固**:
  1. **margin_trading schema col_map** (`analysis_v2/data/tushare_adapter.py::get_margin_trading`):
     补全 6 字段映射 (`rzye/rzmre/rzche/rqyl/rqmc/exchange_id`) → schema
     (`margin_balance/margin_buy/margin_repay/short_balance/short_sell/symbol`)
     + 把 `exchange_id` SSE/SZSE 归一为 `SSE.SH`/`SZSE.SZ` 分级 + drop schema 外 tushare extras
     (rqmcl 融券偿还/rqye 融券余量/rzrqye 融资融券余额)。删除 8 个 (2026-07-06~07-15) 用 tushare 原列名写的坏 partition。
     看守测试 `tests/data_download/test_margin_trading_schema_fix.py` (6 用例)。
  2. **industry_daily schema col_map** (`analysis_v2/data/tushare_adapter.py::get_industry_daily`):
     补 5 字段映射 (`ts_code/name/pct_change/vol` → `industry_code/industry_name/change_pct/volume`)
     + drop extras (`change/pe/pb/float_mv/total_mv/symbol`)。新 backfill 脚本
     `scripts/data/fix_industry_daily_schema.py` 修 12+3 个 schema drift partition，
     dry-run 全过。`tests/data_download/test_industry_daily_schema_fix.py` (4 用例)。
  3. **daily_basic date 列回填** (`scripts/data/backfill_daily_basic_date.py`):
     从子目录 `date=YYYY-MM-DD/` 路径提取日期反填缺失 `date` 列 atom 写回 3289 个 partition,
     不再跑跨分区读侧 union 全表。`tests/data_download/test_daily_basic_date_fix.py` (4 用例)。
  4. **stock_monthly PK 重复去重** (`scripts/data/fix_stock_monthly_dups.py`):
     一次运行去重 76/87 partition / 68828 行 (每个 symbol×date 写 2 遍)。dedup 后 dry-run 全过。
  5. **north_holdings H 股污染清理 + 写入侧过滤**
     (`analysis_v2/data_download/fetcher.py::_fetch_north_holdings`):
     handler 现在只对 ctx.symbols 中 A 股 (.SH/.SZ/.BJ) 调 `hk_hold(ts_code=...)`，
     跳过 H 股 (.HK) 避免南向持股 (south-bound) 污染 north_holdings 表 (hold_amount NaN
     + symbol=00001.HK)。删除 34 个 (2026-06-03~07-22) 100% HK 污染 partition。
     `tests/data_download/test_north_holdings_fix.py` (3 用例)。
  6. **adj_factor 两天 backfill** (`scripts/data/backfill_adj_factor_missing.py`):
     tushare `pro.adj_factor(trade_date=...)` 单日 ~5540 行额拉，补 2026-07-20/07-21 两天 partition。
  7. **pyarrow read_table 兼容性**: 修复 `test_daily_basic_date_fix.py::test_backfill_idempotent`
     用 `pd.Timestamp(x)` 而非 `.date()` 比较 date 类型，与 schema date 类型断言一致。
  8. **P1-5 (limit_up_pool/limit_down_pool) 已退役**: 按事件驱动 12 张表准则，
     新数据走 `EventLive.fetch()` 按需实时拉，本地缓存漂移 partition 不修。
   9. **回归测试套件新增**: `test_margin_trading_schema_fix.py` (6) + `test_industry_daily_schema_fix.py` (4) +
      `test_north_holdings_fix.py` (4) + `test_daily_basic_date_fix.py` (6) + `test_stock_monthly_dups_fix.py` (3) +
      `test_adj_factor_schema_fix.py` (4) = 27 个新用例。`tests/data_download/` 套件无回归。
      修复中同步落地两项审计发现：
      - `stock_monthly` 87 partition 列顺序漂移 (`date` 在 76 个 partition 中位于中段，11 个位于末尾) →
        以 schema-ordered 列重写 76 个 partition；
      - `adj_factor` 13 个 pre-existing partition schema 漂移 (2 个 large_string + timestamp[us],
        9 个含重复 `symbol` 列, 2 个缺 `_source` 列) → 全部以显式 pa.schema 重写为
        `{symbol: string, date: date32[day], adj_factor: double, _source: string}`；
      增补 `test_no_partition_uses_large_string_for_schema_cols` 看守到 4 个 fix suite 防止
      `pa.Table.from_pandas` 默认 `large_string` / `timestamp[us]` 类型再次混入。
   10. **`backfill_adj_factor_missing.py` 显式 pa.schema 加固**:
       之前脚本通过 `pa.Table.from_pandas(df, preserve_index=False)` 写出 partition 会用
       pyarrow 7+ 默认的 `large_string` (字符串物理类型) + `timestamp[us]` (datetime)，
       与 `adj_factor` 注册 schema (`string` + `date32[day]`) 不一致 → 跨分区读触发
       schema drift 警报。改用 `pa.schema([(symbol, string), (date, date32), (adj_factor, double),
       (_source, string)])` 显式约束，配合 `df["date"] = pd.to_datetime(...).dt.date`
       转 date 对象。
       `test_adj_factor_schema_fix.py::test_backfill_adj_factor_missing_script_uses_explicit_schema`
       静态断言脚本必须包含 `pa.schema(...) + pa.field(...) + schema=schema`，防裸
       `Table.from_pandas` 调用引入新漂移。


  1. **新增** `analysis_v2/cli_commands/field_cmds.py`（649 行 / 5 子命令）: `list / audit / cross-check / docs-check / plan`，**全部 read-only**。对应"5 项准则"第 4 条"如何验证字段是可用的"。
  2. **CLI 注册**: 在 `cli_commands/data.py::register()` 末尾紧跟 `_register_audit(sub)` 加上 `_register_field(sub)`，对外挂载为 `analysis-v2 data field ...`。
  3. **测试**: `tests/cli/test_field_cmds.py`（18 用例）——纯逻辑层（audit 报告结构、cross-check 反向索引、plan dry-run、JSON 输出契约）+ CLI 注册可见性；与既有 `test_schema_consistency.py`（18）+ `test_quality_gate.py`（31）+ `test_data_audit.py`（1）合计 68 个测试零回归。
  4. **audit 规则精化**（[field_cmds.py:201-222](analysis_v2/cli_commands/field_cmds.py)）：原先把所有"主键列被 src 别名引用"打成 `critical` 是漏报错——FIELD_ALIASES 的本职就是跨源字段同一化（tushare 的 `ts_code / sec_code / code` 都走 `symbol`，`trade_date / end_date` 都走 `date / report_date`），见 [tushare_adapter.py:1291-1302](analysis_v2/data/tushare_adapter.py) 即用此映射归一财报周期。降级为 `info` 并说明"是有意跨源字段归一，不可删除"。
  5. **修后输出**: `analysis-v2 data field audit` 现返回 `0 critical / 48 warning (dead_alias) / 321 info, exit code 0`。48 个 warning 全是 `CHINESE_TO_ENGLISH` 翻译条目（schema 列名比对不到），正是该 surfaced 的真实数据：要么是真孤儿可清理，要么是 schema 未注册字段。
  6. **未触及（留给后续轮次）**: `pipeline_cli.py` 调度层接线（item 5 缺口）；`data field add` 真正的 apply 写盘子命令（item 4 后一半）。

## Known Limitations

### Known Limitations

- **`dv_ratio` / `dv_ttm` 已补齐**（Bug 23，2026-07-24 修复）：原 `stock_valuation` 表 tushare_backfill 来源行严重缺 dv 列（早期 backfill 写入失败，部分 partition 仅 1 行）。已通过 `scripts/data/backfill_dv_from_daily_basic.py` 从 `daily_basic` 表 outer-merge 反填：3289 个 partition，13,035,148 个 cell，耗时 40 min。补完后 stock_valuation 行数从 991K → 9.5M (+8.5M 新增)，dv_ratio 非空 cell 从 867K → 8.59M，nan 比例 12.5% → 9.8%（残余 nan 是 tushare `daily_basic` 接口对不派息股票返回 NaN，无 backfill 路径，需走 dividend_plan）。**已知遗留**：stock_valuation 新增的行仅有 dv_ratio/dv_ttm/symbol/date 四列非空，pe/pb/market_cap 等仍 NaN，留给后续 `data sync daily` / `data sync bulk` 重拉补全。复跑命令：`uv run python3 scripts/data/backfill_dv_from_daily_basic.py`。
- **ML v3 rolling_ic_series 路径**（Bug 26，2026-07-31 已修复）：代码侧已不写无日期后缀的 `rolling_ic_series.csv`，`RollingBacktestComponent` 把 ic_series 作为 ctx panel 存档。`data_cache/temp/ml/v3/rolling_backtest/rolling_ic_series_<YYYYMMDD>_<HHMMSS>.csv` 是历史输出。详细修复说明与看护测试见 [docs/known_issues.md](docs/known_issues.md)（"ML v3 rolling_ic_series 路径问题（Bug 26）：✅ 已修复"）和 `tests/test_known_issues_fixes.py::TestIssue5RollingIcSeriesPath`（5/5 通过）。
- **`data_download` 业务逻辑泄漏**（Bug 31，2026-07-30 审计）：`analysis_v2/data_download/` 约 1,260 行业务计算/聚合/运维代码混在 Layer 0 下载层。**先修增量、暂不大搬迁**——禁止新数据写入路径再引入业务派生、涨跌停自算、schema 修复等。看守测试 `tests/data_download/test_no_business_leak_in_write_paths.py` 锁住 `data_writer.py` / `downloader.py` / 7 个 _upsert_write 入口不允许新增业务逻辑；存量业务代码保留至 [docs/data_download_business_leak_audit_20260730.md](docs/data_download_business_leak_audit_20260730.md) §2 列表全量迁移完成为止。
- **Rank 变换单调性**（Bug 27）：对横截面 long/short 策略，任何单调变换（rank、zscore、`abs(rank)`）产生相同的回测指标。这是预期行为，不是 bug。如需有意义地比较变换效果，应使用非 rank-based 策略或对比 directional exposure。详见 `analysis_v2/ml/__init__.py`。


## 变更历史

- 2026-07-28 **数据质量 Bug 29 + Bug 30 — 读侧 schema 防御接通 + `_order_columns` 不再吞 extras**:
  1. **诊断**: 7/15 `bebc2ed1` 已落地 `_align_to_schema` / `compat_after_read`，但 8 个 call site（`core/cache/store.py:394,655,699,725,820` × 5 与 `core/store/duckdb.py:187,231,629` × 3）从未把 `schema=` 接进去——读侧 23 张 schema-drift 表的"missing-column 防御"100% 静默失效，跨分区 `pd.concat` 仍会报 `KeyError`（BUG-29）。初步接入后 `read()` 又出现因子列失踪，定位到 `_order_columns` 在 `schema is not None` 时无条件丢弃非 schema 列，与 `data_quality_remediation_plan.md` §2.4 第 4 步 "保留，不做删除" 相反（BUG-30）。两 bug 互为前置，**必须同次修**。
  2. **修复 (3 文件 / +68 / −10)**:
     - `core/cache/store.py`：5 处 `compat_after_read` 调用补 `schema=`（`_merge_write_inner` 用调用者传入的 schema，其余 4 处用 `FACTOR_BASE_SCHEMA = {symbol: string, date: date}`——最小公共列，因子列走 extras 保留）。
     - `core/store/duckdb.py`：新增 `_resolve_table_schema(table)` 从 `TABLES.get_or_none(table).schema` 查注册 schema；新增 `_infer_schema_from_path(path)` 从路径 `parent.parent.name` 推断表名（解决 `query_by_paths` 没有 `table` 参数的场景），3 处调用补 `schema=`。
     - `core/store/normalize.py`：`compat_after_read` 与 `_order_columns` 新增 `preserve_extra: bool = True` 参数（默认对齐 plan "保留" 意图），schema 列在前、extras 按字母序追加在末尾；显式 `preserve_extra=False` 仍可丢弃，旧行为不退化。
  3. **测试**: 新增 `tests/core/test_schema_consistency.py`（335 行 / 18 测试 / 3 类）——`TestCompatAfterReadSchema`（9）覆盖缺失列补 NaN / 列顺序 schema-first+extras-sorted / int→Int64 还原 / extras 默认保留+显式丢弃 / 空 df / `schema=None` / PK 去重 / symbol 归一；`TestDuckDBTableSchemaResolver`（6）覆盖 TABLES 注册/未注册/路径推断/未知/过短/partition dir；`TestFactorStoreCrossPartitionSchema`（3）**主动复现 23 张表 bug 现场**（day-1 全 4 列 / day-2 缺 `factor_b` → `read_range` 返回完整列、缺列 NaN 自动填回、`pd.concat` 不抛 KeyError）。
  4. **回归**: `tests/core/` + `tests/data_download/` + `tests/factor_batch/` 共 437 测试全过、0 回归。`tests/core/test_quality_gate.py`（22）+ `tests/core/test_null_handling_and_field_maps.py`（写路径绕 schema）未受触动，证明 `_order_columns` 语义改动对 `n()`/`normalize_for_storage` 写路径无副作用。
  5. **契约变化 (code review 关注点)**: 修复后部分列会出现 NaN（旧分区缺列补回 / DuckDB 返回 int 列被还原）——`peak_simple_value` / `ohlc_consistency` 等校验函数需确认对 NaN 处理符合预期；下游假设"读到全列"的位置现在可能读到 NaN，需补单测。
  6. **未触及 (留给 plan §二 后续任务)**: Phase 1 任务 1.3（`_cleanup_stale_files` —— 同期 `21b5f3c9` 用 pid+uuid tmp 文件名缓解并发写踩踏，stale 清理函数本身仍未实现）、方案 2-B（旧分区 backfill）、方案 2-C（残留文件清理）、§2.6 写路径单测补强（已存在 55 个测试覆盖大部分）、§2.7 CI audit 检查。
  7. **登记**: `docs/bug_summary_20260728.md`（详细 diff + 复现命令）、`docs/known_issues.md` Bug 29/30 + ✅ 已修复。

- 2026-07-28 **docs/tasks 重构：命令对照真实 CLI 校正 + 机械看守**（上一条清理只修了文档路径，没验证命令是否存在）:
  1. **失效命令全面校正**：对照 argparse 命令树逐条验证，发现大面积失效——
     `research ga-explore*`（GA 已退役）、`research mine`、`research weekly`（→ `eval weekly`）、
     `research ml`（→ `mine ml`）、`research report`（`report_commands.py` 从未注册进
     `_DOMAIN_SPECS`，整个域不可达）、`research champions-sync`（→ `mine sync`）、
     `evaluation evaluate-batch`（→ `eval evaluation evaluate-batch` 三段式）、
     `factor compute pool --name`（**无此子命令**，计算入口是 `factor factor-batch`）。
  2. **参数名校正**：`data sync` 是 `--start/--end/--tables`（非 `--start-date/--end-date/--table`）；
     `eval run` 是 `--factor/--factors` + `--periods`（**无** `--horizon/--pool/--neutralize/--direction`）；
     `mine ml` 只有 `--train-end/--test-end/--n-estimators/--learning-rate/--max-depth/--min-samples-leaf/--backtest`
     （旧手册的 `--pool/--label/--n-factors/--calibrate/--drift-check` 全部不存在）；
     `factor factor-batch` 反而用 `--start-date/--end-date`（CLI 既有不一致，已在手册标注）。
  3. **"task 域不存在"是错的**：`task` 域存在（脚本模板生成器 `task create/list`）；
     真正不可达的是 `pipeline_cli.py`（`run/status/logs/list/cancel/wait`），
     它未注册 → `--background` 能提交但**没有命令能查 task_id**。已在 `_common.md` §三 如实记录。
  4. **新增 `docs/tasks/README.md`**（索引 + 分诊表 + 目录规约）与 **`_common.md`**
     （输出约定 / 后台任务 / 错误铁律 / **并发红线**），各手册不再重复公共内容。
  5. **并发红线入册**：因子写入只有进程内 `threading.Lock`、`write_atomic_parquet` 的
     tmp 名固定、读路径无隔离——并发跑因子计算会静默丢列/读到撕裂面板。
     手册前置检查统一加 `ps aux` 并发检查。详见 `docs/plans/data_factor_lifecycle_plan_20260728.md`。
  6. **目录归位**：`factor_mining.md` → `docs/archive/task-factor_mining-retired.md`（加退役说明）；
     `event_mining.md` → `docs/design/task-event_mining-draft.md`（设计草案非手册）；
     5 个迁移/清理计划 → `docs/plans/`。docs/tasks 从 15 个文件收敛到 10 个（8 本手册 + 索引 + 公共约定）。
  7. **机械看守 `tests/test_docs_task_commands.py`**：从手册 bash 块抽 `analysis-v2 ...`
     对照真实命令树断言子命令存在。这是防再腐烂的关键——改 CLI 名必须同提交改手册。
     验证：对已退役的 factor_mining 手册可抓出 8 条失效命令。

- 2026-07-28 **AGENTS.md + docs/tasks/ 跨文件清理 (P0-P4 修复)**:
  1. **断裂引用修复 (P0)**: 7 个 task 文件中 `docs/task_automation_plan_20260701.md` 路径修正为 `docs/plans/`。`data_sync.md` 中 `数据源字段血缘完整文档` 路径修正为 archive 目录。`ml_train.md` 删除不存在文档。
  2. **不存在的命令引用清理 (P0)**: `data_sync.md` 删除不存在的 `data qa` 引用。`event_mining.md` 标注为“设计草案”，说明模块和 CLI 尚未实现。
  3. **行号引用全面替代 (P1)**: 所有 task 文件中 `research.py:3xxx` 等过时行号引用替换为实际文件路径（`mine.py`、`report_commands.py`、`research_cmds.py`），因 `research.py` 已从 5000+ 行重构为 1371 行。
  4. **AGENTS.md 正文同步 (P2)**: 数据同步常用命令补充 `funds`/`news`。`doctor` 和 `task create` 加入常用命令章节。任务模式表补充 `add_strategy.md` 和 `event_mining.md`。
  5. **过时路径清理 (P4)**: `data_sync.md` 中 `_sync_log.jsonl` 更新为 `data_cache/temp/audit/<run_id>/manifest.json`。

- 2026-07-25 **full-scan 评估链 10 项修复 + stock_daily 三复权行读侧加固**:
  1. **`ic_t_stat` 错列 (P0)**: `scripts/debug/_full_eval_render_html.py::_normalize_results_p1` 旧版把 `ic_ir` 直接复制进 `ic_t_stat`（1124/1124 行全错）；现改为推导 `t = ic_ir × √n_dates`（与 scipy ttest 数值等价），新版 `fast_ic_eval` 已直接输出真 t-stat。
  2. **gate_results.csv `ic_ir` 名不副实 (P0)**: `scripts/debug/_full_eval_v5_p2_redo.py` 用 facade `ic_summary["ir"]`（= t-stat 的兼容字段）填 `ic_ir` 列；改用 `true_ir`（mean/std 真 IR）。同时 p2_redo 窗口从硬编码 2024-01-01 改为读 `<src>/result.json` 的 start/end（可用 --start/--end 覆盖），修掉 gate 统计与 P1 窗口不一致导致的 champions 漂移。
  3. **HTML 静默丢 205 因子**: render 基表从 `results_p1_top.csv`（919 行，过滤后）改为 `results_p1.csv`（全量），被 min-dates/min-coverage 过滤的因子以 `filtered` 灰显样式展示并计入图例，不再消失。
  4. **coverage 一名两义**: P1 `coverage_proxy`（n_stocks/全市场）与 gate density（panel 非空率）拆成两列：HTML 显示 `Cov(stock)` + `Gate Cov`（带口径 tooltip）；gate 输出列显式命名 `coverage_stock`（`_full_eval_v5.py`）/ `coverage_density`（p2_redo）；render 不再用 gate coverage 覆盖 P1 列。
  5. **grp_* 全空**: `analysis_v2/core/fast_ic.py::fast_ic_eval` 新增向量化 5 分位分组收益导出（`grp_n_groups/grp_bottom_mean/grp_top_mean/grp_top_minus_bottom/grp_monotonic`），复用同一 pct-rank 矩阵。
  6. **score 小样本满分**: 已有未提交修复（`_sample = clamp((n-30)/120)`）随本次重跑生效；n=10 因子不再拿 100 分。
  7. **full_eval.csv 变为正式产物**: 由 `_full_eval_render_html.py` 统一写出（P1 + gate + champions + trend 合并），删掉 `p1_ic_ir`/`ic_pvalue` 重复列和从未计算的 `ls_*` 占位列；下游 cond_ic / audit 依赖的 `factor/ic_ir/ic_p_value/n_dates/n_dates_ic/coverage` 全保留。
  8. **stock_daily 三复权行读侧加固 (P0, 数据腐败)**: 2026-05-28 起的 stock_daily 分区被 sync 写成每股 3 行（adjust = none/hfq/qfq），`load_market_panel` 的 `pivot_table(aggfunc="first")` 靠行序碰运气，07-08 / 07-15 两天为 ~920 只股票选中 hfq（价格 ×1e4）或错尺度 qfq 行 → close 面板 1000x 尖刺 → 当日 mean |ret| 达 6.4~8.8，spread/score 全被污染（IC rank 不受影响）。修复：`factor_cache.py::load_market_panel` 读取 `adjust` 列并按 none > qfq > hfq 优先级确定性去重。新增 3 个回归测试 `tests/test_factor_cache_extended.py::TestLoadMarketPanelAdjustDedup`。**注意**: 三复权行是写入侧现状，适配器是否应只写单变体留待后续决策。
  9. **旧 run 就地修复 + 全新重跑**: `evaluation_full-scan_20260723_212205_798248` 的 full_eval.{html,csv} + gate_results.csv 已用修复后脚本重生成（champions 11→10，因阈值语义修正）；sync 结束后全新重跑产物在 `evaluation_full-scan_20260725_135332_1241f4`（932 因子全量，trend 复用旧 919 行文件，875 行命中）。
  10. **验证**: `tests/core/test_fast_ic.py` 48 + `TestLoadMarketPanelAdjustDedup` 3 + factor_cache 套件共 79 passed。复跑命令：`uv run python3 scripts/_full_eval_v5.py --start 2026-01-05 --end 2026-07-21 --min-files 1 --workers 2 --min-dates 50 --min-coverage 0.3 --skip-trend && cp <旧run>/trend_half_split.csv <新run>/ && uv run python3 scripts/debug/_full_eval_render_html.py --eval-dir <新run> --period "2026-01-05 ~ 2026-07-21"`。

- 2026-07-24 **Bug 23 dv_ratio / dv_ttm 补齐完成**:
  1. **诊断**: stock_valuation 表 3289 个 partition 中早期 backfill 写入失败（部分 partition 仅 1 行占位）；同时 `daily_basic` 表很多 partition 里 `date` 字段全 None（写入 bug），导致 v4 backfill 脚本 `merge on (symbol, date)` 时 daily_basic 一边全 NaN → 行爆炸。Conftest 抽样：2024-01-02 stock_valuation 仅 1 行 vs daily_basic 5329 行。
  2. **新脚本 `scripts/data/backfill_dv_from_daily_basic.py`** (197 行)：并行 IO（pyarrow + ProcessPoolExecutor, 8 workers）+ 从 partition 路径提取 partition date 反填缺失的 date 列 + outer merge（不只是 fillna，而是 union 行：把 daily_basic 表中 stock_valuation 缺失的 symbol 行引入）+ 仅以 dv_ratio/dv_ttm 字段填充，其他字段保留 NaN 留给后续 `data sync bulk` 重拉补全。
  3. **dry-run 验证**: 8,532,659 行新增到 sv (991K → 9.5M), dv_ratio 填充 7.7M cells, dv_ttm 填充 5.8M cells。
  4. **100 partition 试跑** (先验证耗时与质量)：1.8 秒内完成 dry-run + 90 秒完成写回；2026-07-22 这类已完整 partition 之外，2018 年早期 partition 行数从 1 提升到 3000+，dv_ratio nan 比例从 100% → ~7%（接近 tushare 接口不派息股票下限）。
  5. **全量执行**: 后台串行写 3289 个 partition, 用 StoreManager.upsert_write（含 quality gate 校验 + schema 强转），**3289 partitions updated, 13,035,148 cells filled, 2418s (~40 min)**。
  6. **结果验证** (`scripts/data/scan_dv_nan.py` 重扫):

     | 指标 | before | after | 改善 |
     |---|---|---|---|
     | stock_valuation 总行数 | 991,325 | 9,519,440 | +8.5M (+860%) |
     | dv_ratio 非空 cells | 867,367 | 8,586,881 | +7.7M (+890%) |
     | dv_ratio NaN 比例 | 12.5% | 9.8% | -2.7pp |
     | dv_ttm 非空 cells | 681,407 | 6,494,732 | +5.8M (+851%) |
     | dv_ttm NaN 比例 | 31.3% | 31.8% | +0.5pp（行数大增后比例降低有限但绝对非空量大增） |

     残余 ~10% / ~32% nan 比例与 `daily_basic` 原表本身 9.9% / 31.7% 一致，是 tushare `daily_basic` 接口对不派息股票返回 NaN 的下限，**无法靠 backfill 再降**，需 dividend_plan 路径补全。
  7. **遗留**: stock_valuation 新增的 8.5M 行仅有 dv_ratio/dv_ttm/symbol/date 四列非空，pe_ratio/pb_ratio/market_cap/pe_ttm 等仍 NaN —— 留给后续 `data sync daily` / `data sync bulk --re-download` 重拉时由 tushare 接口补全。3289 个 partition 写回时 quality_gate WARN 行数 11049 vs sv 3000~5500 — 这是已知的中间状态，不是数据退化。
  8. **新增辅助脚本**: `scripts/data/scan_dv_nan.py` (90 行，并行 IO 1 秒扫完 3289 partition)，后续验证 dv 列健康度。
  9. **复跑命令**:
     ```bash
     # 1) 验证现状
     uv run python3 scripts/data/scan_dv_nan.py --table stock_valuation --cols dv_ratio dv_ttm
     # 2) 全量 backfill
     uv run python3 scripts/data/backfill_dv_from_daily_basic.py
     # 3) 试跑 100 个 partition（验证脚本逻辑）
     uv run python3 scripts/data/backfill_dv_from_daily_basic.py --limit 100
     ```

- 2026-07-22 **数据质量加固落地 + 重跑全表扫描验证 (PR #20 + 本次补完)**:
  1. **PR #20 数据质量加固 (claude/data-quality-robustness-9v479j, 2026-07-15)**：基于 2026-07-08 全表扫描（108 张表，25 张非 HEALTHY）落地 6 项 fix + 1 项 write-side gate，共 845 行新增/334 行删除：
     - **Fix 1 — 读侧 schema 对齐**：`analysis_v2/core/store/manager.py:680 _align_read_schema` + `:36 _cast_column`。从磁盘读出的 DataFrame 自动补齐注册 schema 中缺失的列（填默认值）、注入分区键列、按注册类型做 dtype 强转。**单点修改，下游所有 CLI/API/FactorCache 自动受益**。
     - **Fix 2 — 写入侧 stale 文件清理**：`analysis_v2/core/store/parquet.py:395-397`，`AtomicWriter.write` 末尾清理同分区目录里除新文件外的 `.parquet`，**新分区不会再累积 dual-write 碎片**。
     - **Fix 3 — 写入侧质量门 (新增 quality_gate.py, 394 行)**：`analysis_v2/core/store/quality_gate.py` 提供 `QualityGate.run()`，对每张表写入前/后做 PK 唯一性、关键列空值率、schema 漂移、分区键列存在性等结构化校验。`data_download/fetcher.py`、`data/router.py`、`data_download/normalizers.py` 全部接入。
     - **Fix 4 — `fund_portfolio` 列映射修正**：`data/tushare_adapter.py:2022-2050 get_fund_portfolio` 加 col_map，把 tushare 实际返回的 `ann_date→date, mkv→market_value, amount→shares, stk_mkv_ratio→weight` 重新映射成注册 schema 的命名。**修复效果**：表评分 65 WARN → 80 (EXACT MATCH)。
     - **Fix 5 — `ANALYST_REPORT` schema 清理**：`core/schemas/news_event.py:45-66` 从 schema 字典移除 `target_price` (100% 空) 和 `author` (99.7% 空) 两个无意义字段。
     - **Fix 6 — normalize_symbol method-not-function bug 修复**：`data/tushare_adapter.py::get_dividend_detail` 内部原调用裸 `normalize_symbol(ts_code)` 改为 `self._normalize_symbol(ts_code)`，避免 unbound method 错误。
     - **Fix 7 — 字段映射单一来源**：所有 adapter 的列重命名收敛到 `data_download/normalizers.py`（340 行重构），从 adapter 内散落的 rename 提到一个统一入口。
  2. **本次 (2026-07-22) 重跑全表扫描验证**：`data_cache/temp/research/audit_20260722/`（重跑 `run_audit.py`，对比基线 2026-07-08）。脚本发现 calibration bug（`str` ≠ `string` 误判）后给出"调整分"列。结论：
     - **CRITICAL 表: 2 → 0（-100%）**。`financial_income` (0→74) / `financial_balance` (0→68) / `fund_list` (9→75) / `stock_info` (61→75) 全部从失败/退化桶救出。
     - **整体均值 67.6 → 81.8 (+14.2)**。HEALTHY 表 83→62（被 calibration bug 误降分，adj 后实际是 62），但均值大幅上升。
     - **Dual-write 实测归零**：`stock_valuation` 0/3288 多文件分区（基线 2432/3275 = 74% × 2.6 avg），`stock_daily` 0/3288（基线 1069/3274 = 33%）。
     - **未完成**：① `analyst_report` / `stock_valuation` / `daily_basic` schema 改了但旧数据未重写（仍以多列/缺列形式存在），需 `data sync bulk --re-download` 触发 backfill；② `share_structure` / `stock_pledge_detail` 部分映射不完整；③ 9 张无数据表 (`call_auction` / `index_minute` / `stock_minute` / `macro_series` / `stock_hot_rank` / `stock_news` / `policy_news` / `interactive_qa` / `news_flash`) 仍 NO_DATA，需用户决策后再补 adapter。
     - 复跑命令：`uv run python3 data_cache/temp/research/audit_20260722/run_audit.py`；对比报告：`data_cache/temp/research/audit_20260722/comparison_report.md`。
  3. **5 张高优先级表 `pd.concat` 列数验证** (2026-07-22)：`fund_portfolio` EXACT MATCH (7/7) ✓；`financial_income` 40 cols (vs schema 38, 多了 announce_date/type) ✓；`stock_valuation` 14 cols (缺 date/pe_ttm/pub_date，需 backfill)；`stock_daily` 12 cols (缺 change/change_pct/date，需 backfill)；`analyst_report` 存在 2 个不同 col set (8 vs 9)，drift 未完全消除。
  4. **游离文件清理脚本 (本次新增)**：`scripts/migrate/cleanup_free_parquets.py` (222 行)，按 plan §6.3 流程备份到 `data_cache/tmp/legacy_free_parquet_backup/`，7 天观察期过后用 `--delete-backup` 删。**本次已执行**：11 个游离文件 moved，4 个 already missing，0 错误。MANIFEST.txt 记录每次操作。脚本支持的 flag：`--dry-run` / `--yes` / `--list-backup` / `--delete-backup`。
  5. **新增 28 个回归测试**：`tests/test_data_quality_fixes.py` (580 行) 覆盖 6 项 fix + `_cast_column` 的 7 种 dtype，**28 passed in 0.51s**。该测试文件是 PR #20 修复的回归保护。
  6. **复跑命令汇总**：
     ```bash
     # 1) 重跑扫描
     uv run python3 data_cache/temp/research/audit_20260722/run_audit.py
     # 2) 验证 6 项 fix 仍工作
     uv run pytest tests/test_data_quality_fixes.py -v --no-cov   # 28 passed
     # 3) 验证 dual-write 归零
     for d in data_cache/market_data/daily/{stock_valuation,stock_daily}/date=*; do
       cnt=$(ls "$d"/*.parquet 2>/dev/null | wc -l)
       [ "$cnt" -gt 1 ] && echo "$cnt $d"
     done
     # 4) 7 天后删游离文件备份
     uv run python3 scripts/migrate/cleanup_free_parquets.py --delete-backup
     ```
  7. **风险与未做**：
     - ✅ **已完成（2026-07-22 第二轮）**：
     - **CI audit gate**：仍**未做**（低优）。
     - **数据回填**：✅ **完成**。`analysis-v2 data fix` 把 stock_valuation 3286/3288 分区重写（score 50→100）；新增 `scripts/migrate/strip_orphan_columns.py` 把 analyst_report 960 + daily_basic 2066 分区的多余列删掉（score 73/69→100）。共重写 6574 分区，0 错误。
     - **脚本校准**：✅ **完成**。`run_audit.py:34` 加 `"str": "string"` alias，phantom dtype_issue 从 99 降到 59，均分 67.6→78.3，HEALTHY 38→86。

- 2026-07-21 **W3.1 wide-universe 落地 + v21 复合 alpha 负面结果 + conditional-ic CLI 上线**:
  1. **W3.1 wide universe 实证拿到正结果**：`analysis-v2 etf backtest` 新增 `--universe {hs300,hs300_zz500,all_a,concept:CODE}` flag（`analysis_v2/cli_commands/etf.py`）。默认 `hs300` 字节锁住 v19 行为；`hs300_zz500` 合并 HS300 PIT + ZZ500 PIT 89 个月度 snapshot（从 `data_cache/market_data/snapshot/index_components/`，**不是 `index_weight` 的 14 dates**）→ 800-symbols wide universe。新增 5 个单元测试 `tests/test_etf_backtest.py::TestUniverseMergeHelpers`（21 测试全过）。
  2. **wide universe 实证 (2020-01 ~ 2026-06)**：baseline HS300 Sharpe=1.110 AnnRet=28.5% MaxDD=-35.3%；**wide HS300+ZZ500 Sharpe=1.301 （+17.3%）AnnRet=35.9% MaxDD=-27.2%**。**IS (2020-2024)**：baseline 0.917 → wide **0.991**（+8.0%）。**OOS (2025-2026)**：baseline 1.902 → wide **2.522**（+32.6%）。三段全面碾压。关键：universe 宽度是 v19 输入参数、不增加 DSR trial 校正严苛度。结果可复现命令：`analysis-v2 etf backtest --mode beta_alpha --universe hs300_zz500 --start 2020-01-01 --end 2026-06-30 --json`。
  3. **概念板块 universe 试错拿到负面结果**：`concept:CODE` 模式用 `data_cache/market_data/meta/concept_member/concept_member.parquet` 的 latest snapshot（1324 个 concept_code × 14260 symbols），但**无 PIT 历史**（`include_date` 全 NaT），含 lookahead bias 仅作乐观估计上界。**8 个中等大小概念板块 (200-700 成分股) 试错**：所有 Sharpe 0.0~0.79，**全部低于 wide HS300+ZZ500 (1.30)**。最好的 concept 700306 (497 stocks) Sharpe=0.79 MaxDD=-47%，仍是 wide universe 的 60%。**结论**：当前 concept_member latest snapshot 不足以撑 backtest，需要 PIT 历史 (每月 sync 至少 5+ 年) 才能严谨评估。命令：`analysis-v2 etf backtest --mode beta_alpha --universe concept:700306.TI --start 2020-01-01 --end 2026-06-30 --json`。
  4. **v21 复合 alpha 验证拿到负面结果**：把 conditional-IC 榜单上的 rev5 / bbic (IC=-0.326 / -0.359, FDR 显著, 与 vpt20 corr 0.06 / -0.09) 等权或 IC-IR 加权叠加到 vpt20，run_beta_alpha 跑 NAV 反而 Sharpe 从 1.10 砸到 0.22。原因：z-score 等权复合在 monkey-patch 路径下 alpha_scores 大量 NaN → dropna 后 top-N 选到同一组 stocks 都不在 HS300 PIT 内 → fallback CASH_ETF (511880.SH) → NAV=1 不动。**结论**：condition-IC 排名 top 的因子，直接叠加到 vpt20 反而降低 Sharpe，与 §0.5 假设"换评估方法比换因子更关键"一致。**该方向 W1.2 卷复合因子已结束**，转向 W3.1 universe 宽度。脚本：`scripts/debug/eval_composite_alpha_v21.py`。
  5. **W1.2 conditional-ic CLI 上线**：`analysis-v2 eval conditional-ic --start --end [--factor-list] [--reference] [--fdr-alpha]`（`cli_commands/eval_cmds.py::_cmd_conditional_ic`）+ `analysis_v2.api.conditional_ic()` 公开函数 + `do("conditional_ic", ...)` dispatch。`backtesting/etf_backtest.py::compute_beta_alpha_eligibility` 复刻 run_beta_alpha 内部"月末选 top-3 ETF → ind_map → ∩ HS300 PIT"算法（215 测试锁住）。修复因子 columns 大小写不匹配 bug：FactorCache 返回小写，HS300 PIT 用大写 → column ∩ eligible 为空 → 全部 n_dates=0；handler 内统一 upper()。修复 vpt20 reference 没缓存：FactorCache 不含 vpt20，handler 内 fallback `_compute_vpt20(close_panel, vol_panel)` 现场算。**50 因子中等规模 e2e 跑通**：19 命中 cache，**10 个 FDR 显著**（含 `computed_rev5` IC=-0.326 IR=-4.65 corr_vpt20=0.06、`bbic` IC=-0.359 IR=-1.48 corr=-0.09、`cci_15/20/10/88` IR 1.2-1.6、`aroon_down/up_25` IR ±1.0、`bull/bear_power` IR 1.4）。命令：`analysis-v2 eval conditional-ic --start 2020-01-01 --end 2026-06-30` 扫全库。结果输出：`data_cache/temp/evaluation/<run_id>/conditional_ic_ranking.csv`。26 个单元测试全过。**全库 1468 因子扫完**：477 因子有数据，**109 个 FDR 显著**，top: `theme_temp_composite` (IC=+0.46) / `signal_bias_extreme` (+0.45) / `emac_20` (-0.42, n_dates=651) / `combined_factor` (+0.41) / `bbic` (-0.36) / `computed_rev5` (-0.34)。结果：`data_cache/temp/evaluation/cond_ic_full_v2.csv`。报告：`data_cache/temp/evaluation/cond_ic_full_v2_report.md`。
  6. **修复 v19 latent bug**：`etf_backtest.py::run_beta_alpha` 内 fallback `pos = [(CASH_ETF, 1.0)]` (511880.SH 不在 ETF_CODES) 在 daily P&L 阶段调 `stock_close.loc[t, '511880.SH']` 触发 KeyError。baseline 偶尔不触发因 vpt20 早期没 fallback；v21 大量 fallback 才暴露。修在脚本侧（`eval_w31_wide_universe.py` / `eval_composite_alpha_v21.py`：加载完 etf_close 后塞 `511880.SH` 全 NaN 列），不动 v19 字节锁。

- 2026-07-14 **行业轮转 v3 + addendum 全量交付 + GATE 1 汇总**:
  1. v3 主计划 + v3 addendum 落盘：`docs/research/industry_rotation_research/{11,12}*.md`
  2. M1 强化 (rolling dynamic step) 24 cells × 17 windows 跑通, **G1 PASS**: expanding avg Sh=0.832, rolling avg Sh=0.770, Δ=-0.062 (`w1v3_rolling_20260714_165447`)
  3. M8 真正 OOS locked params 一次性 test, **G1 PASS**: OOS Sh=1.918, Δ=+0.060 vs IS 1.978 (`oos_locked_recheck_20260714_034941`)
  4. M7 multi-horizon IC 跑通, **NO-OP**: 10d 已最优 (IC=-0.105), 锁 10d baseline (`multi_horizon_ic_20260714_085139`)
  5. M9 两层 quant+human 跑通, **REJECT**: D 1.031 < A 1.215 - 0.1, proxy human 引入噪声, 退 v3 M5 quant_only (`two_layer_20260714_085207`)
  6. M3 ST 过滤 **INDETERMINATE**: PIT 覆盖仅 2026-05-08~07-14, 历史无 PIT, w05 弱窗无法证伪
  7. M6-pre H2 决策 **DEFER**: PIT 历史缺, 4-8 周重建工程 + alpha 不确定, 排到 P3 (`h2_infra_decision_20260714.md`)
  8. GATE 1 汇总 7 大门: G1 ✅ / G2/G5 PENDING (M4) / G3 N/A (G6 REJECT) / G4 INDETERMINATE / G6 REJECT / G7 DEFER
  9. 业务结论: W12 前不上实盘, 走 paper trading (H+N 50/50 locked, 起步 1000 万); 真实 human_picks + ST PIT 历史 + paper slippage 三门收口后到 GATE 2 再评
  10. 风险 R8 (ST PIT 滞后) 标 NEW, R9 (双因子等权 vs 动态) 标 NEW, R10 (M1 quick vs full 数字差异 0.011) 标 NEW
  11. 复跑命令见 `15_gate1_decision.md` §9

- 2026-07-13 **数据同步计划重构（FUNDS_PLAN + NEWS_PLAN）**:
  1. 新增 `FUNDS_PLAN`：fund_list / etf_list / lof_list 三张元数据表移出 DAILY_PLAN，按键需通过 `analysis-v2 data sync funds` 同步（季频更新，每日跑纯浪费）
  2. 新增 `NEWS_PLAN`：industry_news_sentiment / concept_sentiment 两张情感聚合表移出 DAILY_PLAN，按键需通过 `analysis-v2 data sync news` 同步
  3. CLI `data sync` plan choices 增加 `funds` / `news` 子命令
  4. `news_sentiment_daily` 标记为 DEPRECATED（所有 adapter 返回空，不再同步）
  5. 影响：`data sync daily` 从 13 张表减到 10 张表（stock_daily / index_* × 5 / fund_nav / etf_hist），每期 ~260 MB 事件层 + 小额 sentiment 不再每日触发

- 2026-07-12 **composite_fscore_quality 契约测试 + OOS 绩效回归锁**:
  1. 新增 `tests/strategies/test_composite_factor.py`（15 个用例，13 passed / 2 skipped）
     - `TestRegistration`：注册名 / aliases / category / cross_sectional / depends_on / compute+compute_batch / 无 abstractmethods
     - `TestOOSPerformanceBaseline`：params 锁住 `oos_sharpe_2y=1.060`、`oos_annual_return_2y=0.3005`、`oos_max_drawdown_2y=-0.3010`；面板形状合理性；横截面 z-score 行均值 ≈ 0
     - `TestInternals`：`_REVERSED` 集合（`accrual` / `debt_to_equity_ratio`）/ 5 个 source factors / `_zscore_cross_section` 零均值单位方差
  2. 数据相关用例 (`composite_panel` fixture) 在源因子未缓存时 `pytest.skip`，避免假阳；其余契约不依赖数据
  3. 锁定基准：未来任何把 Sharpe 拉到 < 1.0、AnnRet < 25% 的回归都会在此 test 显形
  4. fixture 改 `@classmethod` 形态（pytest 9 class-scoped fixture 不再警告）
  5. 复跑命令：`uv run pytest tests/strategies/test_composite_factor.py -v --no-cov`

- 2026-07-09 **事件驱动数据分层（按需实时拉）**:
  1. `data_download/plans.py` 新增 EVENT_PLAN（11 张表，8 个 stage），从 DAILY_PLAN 抽离 5 个事件型 stage：`block_deal_summary`、`limit_up_pool/limit_down_pool`、`call_auction`、`fund_portfolio`
  2. `data_download/plans.PLANS` 注册 `event` / `ondemand` 别名
  3. 新增 `analysis_v2/data/event_live.py`：顶层 `fetch()` 函数 + `EventLive` 类，封装 10 类事件表的实时拉取（`block_trade` AutoDataSource 当前未暴露，标 `NotImplementedError`）
  4. `analysis_v2/api.py` 新增 `fetch_event()` / `list_event_tables()`，接入 `do()` dispatch
  5. `cli_commands/data.py` 新增 `analysis-v2 data event <table>` 子命令（`--date` / `--symbol` / `--fund-code` / `--industry-name` / `--country` / `--write-cache` / `--json` / `--list`）
  6. 影响：`data sync daily` 不再拉 ~260 MB / 天的事件型数据；龙虎榜等表改为按需实时拉
  7. ruff 通过：`event_live.py` 0 error；`plans.py` 仅新增 DTZ005 已加 timezone.utc
  8. 补全接口：`tushare_adapter.py` 新增 `get_block_trade(date)` 实现（暴露内部已能调用的 `self._pro.block_trade`）；`router.py._ROUTER_CATEGORY` 注册 `get_block_trade`；`abstract_data_source.py` 提供 NotImplementedError 兜底；`event_live.py` `_UNSUPPORTED` 移除 block_trade。`data sync daily --dry-run` 因 `compute_index_valuation.py` pre-existing import bug 跑不动，与本次改动无关
  9. 端到端验证：`data event dragon_tiger --date 2026-07-08 --json` 拉到 96 条；`data event limit_up_pool --date 2026-07-08` 拉到 47 条

- 2026-07-06 **API 缺口补齐 + 反模式拦截**:
  1. `analysis_v2/api.py` 新增 5 公开函数: `custom_factor()`, `neutralize()`, `walkforward()`, `data_quality()`, `group_returns()`
  2. 新增 `analysis-v2 api --help` 子命令（CLI 浏览 API）
  3. 新增 `analysis-v2 doctor <path>` 子命令（识别脚本反模式 + 给迁移建议）
  4. 新增 `analysis-v2 task create <template>` 子命令（从模板生成只复用设施的脚本）
  5. 新增 `analysis-v2 eval comprehensive` 子命令（替代 v1-v7 复制粘贴系列）
  6. 新增 `docs/api_reference.md` 单页全函数参考
  7. AGENTS.md 冷启动延迟 5-8s 神话修正为实测 2.6s
  8. `scripts/debug/` 144 个文件按"用完该删"规则清理
  9. `scripts/archive/` 13 个 v1-v7 文件加 DEPRECATED 头注释

- 2026-07-04 **生产策略评估完成** — 26 个 prod_* 因子 IC + 6 策略回测对比

  **策略绩效 (2018-01 ~ 2025-12, 20d 调仓, 等权持仓)**:
  | 排名 | 策略 | 年化收益 | 夏普比 | 最大回撤 |
  |:---:|:---|---:|---:|---:|
  | 1 | P6 第二工资V1 (4稳定因子) | **+28.21%** | **1.302** | -38.57% |
  | 2 | P1 集中V1 (6短波等权) | +19.44% | 0.847 | -45.79% |
  | 3 | P2 集中V2 (6短波风控) | +19.44% | 0.847 | -45.79% |
  | 4 | P4 最佳V5 (24因子混合权重) | +17.08% | 0.811 | -44.01% |
  | 5 | P3 集中V3 (6短波+2非短波) | +12.22% | 0.542 | -42.70% |
  | 6 | P5 精简V1 (10去冗余等权) | +9.90% | 0.454 | -51.57% |
  | — | 市场基准(等权) | +7.54% | 0.318 | -41.17% |

  **Top-5 因子 IC5d**: prod_amt_std(+0.111), prod_indneut_ret_amt_std(+0.105),
  prod_ret_amt_std(+0.105), prod_volume_amplitude(+0.099), prod_amp_vol_std(+0.089)

  **IC 退化因子**: prod_vol_exchange_ratio(-0.057), prod_rel_volume_momentum(-0.044),
  prod_close_rank_std(+0.002), prod_vwap_price_std(-0.001)

  **修复**: production_strategies.py 重复 P6 注册已去重 (328-367行);
  attribution/reporting.py 未闭合字符串 + theme.py 参数 help 错位已修

  完整评估报告: data_cache/temp/research/production_eval_report.md
  评估脚本: /tmp/eval_production2.py

  简化假设说明:
  - P2 风控(止损/回撤现金)未实现, P2=P1
  - P6 止盈2%未实现
  - indneutralize 在部分因子中近似执行
  - 无交易成本 (实际需 0.1%-0.3%/边)
  - 等权持仓, 日频 close 成交 (非 VWAP)


- 2026-07-04 修复 api.py 三大 Bug:
  1. quick_eval() min_dates=15→10 + 自适应放松（短区间不报空）
  2. evaluate_factors() returns→close_panel + min_dates 参数（原 API 误导传参）
  3. factor_availability() 返回每因子可用性 dict（原为汇总计数）
- 2026-07-04 compute_enhanced_metrics 默认 min_dates=15→10（匹配 quick_eval）
- 2026-07-04 pre-commit hook: 禁止直接 import akshare/tushare/baostock
- 2026-07-06 修复 valuation 类因子（pe/pb/ps/pcf/market_cap/circulating_market_cap）`compute_batch` 增加 fast path：`_ctx=None` 时直接批量读 `stock_valuation`，绕过 PanelContext 构建。修复 `_phase_compute._phase2_multi_date` 在 `--categories valuation` 路径上构建 5500×250×1600 PanelContext 却只用 ~10 列的浪费。新增 `_should_skip_panel_ctx()` helper 让 `financial` file_group 中无 `_ctx` 参数依赖的因子组自动跳过 panel 构建。详见 AGENTS.md 第四条「资源受限场景的因子补算」。
- 2026-07-03 修复 market_state.py 惰性导入 Bug（MarketState / compute_state_conditional_alpha / SentimentCycleRegimeSignal），修复 market state run 数据不存在时的崩溃
- 2026-07-03 全面测试 12+ CLI 命令及其子命令，全部通过
- 2026-07-03 AGENTS.md 补充 FactorCache 高层 API 入口（`core/factor_cache.py`，与 `core/cache/manager.py` 的 FactorCacheManager 并存；前者面向因子面板读取，后者偏底层存取）；ExprEvaluator→compile_formula；修正 4 处 typo（analyse-v2→analysis-v2）
- 2026-07-01 追加 3 章节（任务模式 / 输出约定 / 错误处理），来源 `docs/plans/task_automation_plan_20260701.md` §3.2 / §3.5。配套 7 个任务模板见 `docs/tasks/`。

---

## Scripts 现状分析（2026-07-04 更新）

### 1. 全局数据流

`assess-run` 管道数据流（2026-07-04 验证全部通过）：

```
CLI (analysis-v2 assess-run)
  |-- market_run_all.run()
      |-- run_all.run()
          |-- mode=avail:  _run_factor_availability()
          |   |-- factor_loader.summarize_availability()
          |       仅扫描文件路径，无计算
          |-- mode=assess: four_dim_report.assess_market()
              |-- factor_loader.load_factors() -> FactorCache 标准 API
              |-- dim_metrics.compute_dim_returns() -> IC/分组收益
              |-- significance + report.md
```

因子已在 `data_cache/factors/` 中预计算（通过 `factor_batch.run()` 离线生成 Parquet）。
`assess-run` 不自己算因子，只读 Parquet + 算 IC/分组收益。

### 2. 脚本统计数据（全量扫描）

| 指标 | 值 |
|------|------|
| 脚本总数 | 520 个 |
| 总行数 | ~195,538 行 |
| 调试类脚本 (debug/) | 147 个（28.3%，用完该删） |
| 评估类脚本 (comprehensive_factor_eval_v1~v7 + framework_evaluate_v2~v6) | 17 个，~12,000 行 |

### 3. 模式分类（核心问题）

| 模式 | 数量 | 占比 | 说明 |
|------|------|------|------|
| **自己下载数据** (直接 import akshare/tushare/baostock) | 82 | 15.8% | 其中 49 个硬编码 tushare token |
| **自己算因子** (手动 rolling/MA/MACD/RSI) | 188 | 36.2% | 不用 `factor_batch.run()` |
| **自己算 IC/评估** (spearmanr/corr) | 169 | 32.5% | 不用 `FactorEval.ic()` |
| 直接 pd.read_parquet 遍历分区 | 282 | 54.2% | 不用 `FactorCache`/`StoreManager` |
| 自己算 returns (shift/pct_change) | 216 | 41.5% | 不用 `FactorCache.with_returns()` |
| 自己算分组收益 (quantile/top-bottom) | 44 | 8.5% | 不用 `FactorEval.group_returns()` |
| **复用设施率** | | | |
| 使用 CLI | 16 | 3.1% | 仅 agent10_integrate_v* / eval_pipeline / eval_pool |
| 使用 FactorCache | 14 | 2.7% | 7 个实际使用，7 个只 import 不调 |
| 使用 FactorEval | 4 | 0.8% | 几乎无人用 |
| 使用 analysis_v2.api | 1 | 0.2% | 仅 _reference_script_eval.py |

**结论**：82 个脚本自己下载数据，其中 74 个完全不使用任何设施（CLI/FactorCache/FactorEval）。
评估类脚本从 v1 复制粘贴到 v7，每个都重新实现全套 IC/IR/分组收益。

### 4. 为什么不用设施？--- 根因分析

| 原因 | 受害者 | 验证 |
|------|--------|------|
| **A. 不知道有设施** | 所有脚本写作者 | CLI 有 13 个 domain x 60+ 子命令，只有 16 个脚本（3.1%）使用。Agent 看到旧脚本用 akshare 就照抄 |
| **B. 知道设施但只用低层路径** | 203 个脚本 | import analysis_v2 但只用了 core.config 的路径常量，不知道 FactorCache/FactorEval |
| **C. 脚本延续惯性** | v1->v7 模式 | comprehensive_factor_eval_v1.py 复制 7 次仍是相同代码。每次复制都是"研究提效"，从未考虑重用 |
| **D. CLI 冷启动慢但误解了瓶颈** | 实时研究场景 | analysis-v2 冷启动 ~2.6s（FactorCache 0.4s），相比完整重算（几十分钟）微不足道。早期文档误标 5-8s，实测已澄清 |
| **E. API 层存在但无人知** | Agent 自动补全 | analysis_v2.api 只有 1 个脚本使用。AGENTS.md 里单独写了一节但大多数 Agent 不读 |
| **F. 看到旧代码就模仿** | Agent 默认行为 | 所有评估脚本都是用 pd.read_parquet + df.corr + 循环。核心问题是：不查当前有哪些设施可用，直接照搬之前存在的脚本模式 |

### 5. Agent 复用设施清单（强化版）

#### 5a. 必须前置检查

写任何新脚本前，**必须**依次跑这些命令：

```bash
# 必查 1：有没有现成 CLI 命令
analysis-v2 --help                    # 13 个 domain
analysis-v2 <domain> --help           # 子命令详情
analysis-v2 factor list --json        # 1378 个预计算因子

# 必查 2：有没有统一 API
python3 -c "from analysis_v2.api import list_presets, factor_availability; print('ok')"

# 必查 3：数据是否已下载
ls data_cache/market_data/daily/stock_daily/ | head -3
```

#### 5b. 你要做的事 -> 现成设施 对照表

| 你要做 | 现成设施 | 别做的事 |
|--------|---------|---------|
| 下载行情/财务/宏观数据 | `analysis-v2 data sync` | 别 import akshare/tushare/baostock |
| 访问缓存数据 | `FactorCache.get()`, `FactorCache.load_market_panel()` | 别 pd.read_parquet() 遍历目录 |
| 获取因子面板 | `FactorCache.get_many()`, `.with_returns()` | 别自己算 returns |
| 算因子（上百个） | `factor_batch.run()`, `analysis-v2 factor pool` | 别自己写 MA/MACD/RSI 计算 |
| 因子 IC/IR 评估 | `FactorEval.ic()`, `.ic_summary()` | 别用 scipy.stats.spearmanr / df.corr |
| 分组收益 | `FactorEval.group_returns()` | 别自己分 quantile |
| Long-Short 收益 | `FactorEval.long_short()` | 别自己算 top-bottom |
| 显著性检验 | `FactorEval.significance()` | 别自己实现 ttest / FDR 校正 |
| 完整评估报告 | `analysis-v2 eval run` | 别写 v1-v7 系列 |
| 市场 4d/8d/15d 评估 | `analysis-v2 assess-run` | 别写框架 v2-v6 |
| 市场状态报告 | `analysis-v2 market state report` | 别自己算市场状态 |

#### 5c. 如果必须写脚本（模板）

```python
from analysis_v2.core import FactorCache
from analysis_v2.evaluation.unified import FactorEval

cache = FactorCache()
factor = cache.get("factor_name", start, end)
ohlcv = cache.load_market_panel(start, end)

eval = FactorEval()
ic = eval.ic(factor, returns)
summary = eval.ic_summary(ic)
```

**禁止事项**（写完后检查清单）：
- [ ] 没有 import akshare/tushare/baostock
- [ ] 没有 pd.read_parquet() 直接遍历分区
- [ ] 没有手动计算 IC/spearmanr/pearsonr
- [ ] 没有手动计算 group_returns/quantile/top-bottom
- [ ] 没有手动 pct_change/shift/diff 算 returns
- [ ] 使用了 FactorCache / FactorEval / analysis_v2.api

### 6. 常见反模式（Agent 请注意）

1. **自己下载数据** -> 用 analysis-v2 data sync / StoreManager
2. **自己算因子** -> 用 factor_batch.run() / analysis-v2 factor pool
3. **自己写 IC 计算** -> 用 FactorEval.ic(factor, returns)
4. **写 v1~v7 版脚本** -> 用 analysis-v2 assess-run / analysis-v2 eval run
5. **直接遍历 Parquet 目录** -> 用 StoreManager.read() / FactorCache
6. **factor_loader.py 重新实现全套逻辑** -> 用 factor_batch.run() + FactorEval
7. **因为别人写过类似脚本就模仿** -> 先查 CLI 和 API，有现成设施就用

## Agent Reuse Guidelines（强制）

### 第零条：写新脚本前先跑 doctor

任何新脚本开工前/run 完后，**必须**跑：

```bash
analysis-v2 doctor <path/to/your/script.py>
```

它会告诉你哪些行在重复造轮子，并给出对应的 `analysis_v2.api` / `FactorCache` / `FactorEval` 替换方案。

退出码 0 = 干净，1 = 有反模式。CI 也会跑这个，**不通过不让合**。

**示例**：
```
$ analysis-v2 doctor scripts/phase1_factor_dev.py

scripts/phase1_factor_dev.py — 3 issues

  L12  import tushare                       → Use AutoDataSource / analysis-v2 data sync
  L42  pd.read_parquet("data_cache/...")    → FactorCache().get(name, start, end)
  L87  scipy.stats.spearmanr(factor, ret)   → FactorEval.ic(factor, returns)

Severity: 2 high, 1 medium
```

### 第一条：绝不从零实现

| 你想做什么 | 正确的做法 | 禁止的做法 |
|---|---|---|
| 下载数据 | `from analysis_v2.data import AutoDataSource` / `analysis-v2 data fetch` | `import tushare; ts.set_token(...)` |
| 算因子 | `analysis-v2 factor pool` / `from analysis_v2.factor_batch import batch_compute` | 从零写 `compute_ma5()` |
| 评估因子 | `analysis-v2 eval run` / `analysis-v2 eval tear-sheet` | 从零写 `calc_ic()` |
| 回测 | `analysis-v2 backtest run` | 从零写回测引擎 |

### 第二条：用 CLI，不写临时脚本

**检查顺序**：
1. `analysis-v2 <subcommand> --help` — 看有无现成命令
2. `analysis-v2 factor list` — 看因子是否已注册
3. `from analysis_v2.cli_commands.xxx import run` — 复用 CLI 逻辑
4. 以上都不满足时，才写脚本，但优先用 `from analysis_v2.data.X` / `from analysis_v2.factor_batch.X` 等

### 第三条：数据获取流程

```python
# 正确
from analysis_v2.data import AutoDataSource
source = AutoDataSource()
df = source.get_stock_daily(symbols=["000001.SZ"], start="2026-01-01", end="2026-07-03")

# 禁止——这是 46 个现存脚本的错误模式
import tushare as ts
ts.set_token("4b339...")
pro = ts.pro_api()
df = pro.daily(ts_code="000001.SZ", start_date="20260101", end_date="20260703")
```

### 第四条：因子计算流程

```bash
# 正确
analysis-v2 factor pool --all --start 2026-01-01 --end 2026-07-03
```

```python
# 也可以直接 import
from analysis_v2.factor_batch.batch_engine import BatchOptions, FactorBatchEngine
engine = FactorBatchEngine()
result = engine.compute_all(start="2026-01-01", end="2026-07-03")
```

**资源受限场景的因子补算**：

```bash
# 估值类（pe/pb/ps/pcf/market_cap/circulating_market_cap）
# 已内置 fast path：compute_batch(_ctx=None) 自动批量读 stock_valuation，不构建 PanelContext
analysis-v2 factor factor-batch --categories valuation

# volatility/momentum/technical 类（向量化因子，OHLCV 依赖）
# 内存吃紧时缩小 chunk + 缩短 lookback：
analysis-v2 factor factor-batch --categories volatility \
  --chunk-days 5 --window-months 1 --workers 1

# 强制单串行（最后兜底，慢但绝不 OOM）
analysis-v2 factor factor-batch --categories <cat> --skip-batch --workers 1
```

> 不要因 `factor-batch` 偶发 OOM 就退回写 `pd.read_parquet + 手算`，
> 用上面的旋钮组合控制单批内存即可。
> `--skip-batch` 仅对 5500 只×250天×1600列 的 PanelContext 兜底，
> 大多数场景用 `--chunk-days 5 --window-months 1` 就够。

### 第五条：评估流程

```bash
# 正确
analysis-v2 eval run --factor my_factor --start 2026-01-01 --end 2026-07-03
analysis-v2 eval tear-sheet --factor my_factor --start 2026-01-01
```

```python
# 复用模块（注意：evaluate_factor 位于 ml.platform 下，不可从 evaluation 导入）
from analysis_v2.ml.platform.evaluators.full_evaluator import evaluate_factor
report = evaluate_factor(factor_name, start="2026-01-01", end="2026-07-03")
```

### 第六条：可直接引用的设施

| 模块 | 入口 | 说明 |
|---|---|---|
| `analysis_v2.core.config` | `FACTOR_CACHE_DIR`, `MARKET_DATA_DIR` | 数据路径常量 |
| `analysis_v2.core.field_mapping` | `normalize_symbol()` | 符号标准化 |
| `analysis_v2.core.cli_output` | `header()`, `info()` | CLI 输出格式化 |
| `analysis_v2.data.router` | `AutoDataSource` | 自动路由数据源 |
| `analysis_v2.data.storage` | `StorageDataSource` | 读取本地缓存 |
| `analysis_v2.factor_batch` | `FactorBatchEngine` | 批量因子计算 |
| `analysis_v2.evaluation` | `FactorEval`, `UnifiedEvaluator` | 因子评估（statistics.FactorEval 门面、reporting.UnifiedEvaluator 全流程）；单因子 ML 评估用 `ml.platform.evaluators.full_evaluator.evaluate_factor` |
| `analysis_v2.factors.base` | `FactorRegistry` | 因子注册表（亦经 `factors.__init__` re-export） |

### 第七条：走通一个完整的离线分析

```bash
# 1. 同步数据
analysis-v2 data sync daily

# 2. 算全部因子
analysis-v2 factor pool --all

# 3. 评估因子
analysis-v2 eval run --factor qlib_alpha158_MA5

# 4. 看结果
ls data_cache/temp/evaluation/
```

### 第八条：修改现有脚本的原则

- 不要复制粘贴脚本内容到新脚本
- 如果脚本里有 `TUSHARE_TOKEN` 硬编码，先问用户能不能用 `AutoDataSource` 替代
- 如果脚本从零算因子，先看 `factor list` 里有没有现成的
- 如果脚本自己评估，先看 `analysis-v2 eval --help`

### 第九条：禁止创建分支

任何情况下都禁止创建/切换/推送分支。所有更改直接在 `main` 上工作、提交、推送。如需分支操作，必须先请示用户。
