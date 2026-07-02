# 代码即训练数据 — 基座冻结与数据集生成路线图
> **状态**: 活跃 | **类别**: 计划 | **更新**: 2026-07-02

> 日期: 2026-07-01 (v4)
> 状态: 方案 v3 — 只保留 5 个有独立业务语义的模块
> 配套阅读: `docs/alpha_engineering_roadmap_20260630.md`

---

## 0. 一句话目标

从 `analysis_v2` 中提取 **5 个有独立量化业务含义的模块**，冻结成模型可稳定调用的基座，并结构化抽成可监督的训练数据，支撑 4 个目标：因子挖掘、端到端策略、探索新想法、失败诊断与修复。

**这 5 个模块是**：
1. **因子评估** — 怎么判断一个因子好不好
2. **已有因子** — 60+ 领域因子的代码定义
3. **因子生成框架 + 因子知识** — DSL 引擎 (74 算子) + 冠军/失败因子知识
4. **CLI 命令** — 用户怎么用这个系统
5. **数据获取与清洗** — 数据从哪来、怎么标准化

**不做的事**：其他模块（`mining/`、`ml/`、`backtesting/`、`signals/`、`gates/`、`strategy_lifecycle/`、`core/` 下的辅助工具等）— 要么没有独立业务含义，要么还不够稳定。

---

## 1. 5 个业务模块的精确定义

### 模块 1：因子评估

**业务范围**：输入一个因子 → 计算 IC、分位收益、稳定性 → 输出评估报告

| 文件 | 职责 | 当前状态 |
|------|------|---------|
| `evaluation/unified_types.py` | `FactorSpec`(输入) + `FactorCertificate`(输出) | 设计干净但只有 `unified.py` 用 |
| `evaluation/unified.py` | 统一评估入口：FactorSpec → Gate 序列 → FactorCertificate | **应是唯一入口，但目前不是** |
| `evaluation/fast_batch_evaluator.py` | 批量评估加速 | 重复实现 |
| `evaluation/core.py` | 最早的评估入口 | 应废弃 |
| `evaluation/full_evaluator.py` | 另一个评估入口 | 应废弃 |
| `evaluation/types.py` | 评估类型定义 | 与 `unified_types.py` 重复 |
| `evaluation/report_builder.py` | 评估报告生成 | 独立功能 |
| `evaluation/factor_report.py` | 因子报告 | 独立功能 |
| `evaluation/reporting.py` | 报告输出 | 独立功能 |
| `core/ic_core.py` + `_ic_kernels.py` | IC 计算的唯一源 | 应强制所有入口走这个文件 |
| `core/config.py` | 评估相关的路径配置 | 稳定 |

**业务里程碑**：`unified.py` 成为唯一入口。`types.py` 并入 `unified_types.py`。所有 IC 计算都走 `core/ic_core.py`。

**训练用途**：教模型"一个因子从输入到判定结果完整的流程是什么"。

---

### 模块 2：已有因子

**业务范围**：67 个因子文件，每个文件定义了一大类因子的计算逻辑。

| 核心文件 | 业务含义 |
|---------|---------|
| `factors/momentum.py` | 动量因子（20/60/120 日、RSI 等） |
| `factors/volatility_extended.py` | 波动率因子 |
| `factors/volume.py` + `volume_extended.py` | 量价因子 |
| `factors/technical.py` + `technical_talib.py` | TA-Lib 技术指标因子 |
| `factors/financials.py` | 财务因子 |
| `factors/money_flow.py` | 资金流因子 |
| `factors/macro.py` + `macro_base.py` + `macro_beta.py` | 宏观因子 |
| `factors/size_derived.py` | 市值因子 |
| `factors/style_growth.py` + `style_quality.py` + `style_value.py` | 风格因子（成长/质量/价值） |
| `factors/sentiment.py` + `news_factors.py` + `news_sentiment_factor.py` | 情绪/新闻因子 |
| `factors/barra.py` | Barra 风险因子 |
| `factors/candlestick.py` | K 线形态因子 |
| `factors/industry.py` | 行业因子 |
| `factors/intraday*.py` (7 个文件) | 日内因子 |
| `factors/return_derived.py` | 收益衍生因子 |
| `factors/signal_factors.py` | 信号因子 |
| `factors/stat_factors.py` | 统计因子 |
| `factors/risk.py` | 风险因子 |
| `factors/events.py` | 事件因子 |
| + 其他 ~30 个文件 | 各类专用因子 |

**不包含**：`factors/expression/`（那是模块 3 的 DSL 引擎）、`factors/qlib/`、`factors/api/`、`factors/commercial/`、`factors/external/`（第三方集成，不承担独立业务知识）

**业务里程碑**：给每个因子文件加 `__all__` 和结构化 metadata 导出。

**训练用途**：教模型"有哪些因子、每个因子的选股逻辑是什么"。

---

### 模块 3：因子生成框架 + 因子知识

**业务范围**：组装因子（DSL 引擎）+ 已经验证过的因子知识（冠军、失败），这是整个项目最独特的资产。

#### 3a：DSL 因子生成框架

| 文件 | 职责 |
|------|------|
| `factors/expression/functions.py` | **74 个算子**（SMA/EMA/HHV/LLV/REF/CROSS/…）— 因子生成的"基元" |
| `factors/expression/lexer.py` | 表达式词法分析 |
| `factors/expression/parser.py` | 表达式语法分析 → AST |
| `factors/expression/compiler.py` | AST → 可执行代码 |
| `factors/expression/evaluator.py` | 表达式求值 |
| `factors/expression/safe_eval.py` | 安全求值（沙箱） |
| `factors/expression/phase2_ops.py` | 二期算子 |
| `factors/expression/panel_phase2.py` | 二期面板操作 |

#### 3b：因子知识（冠军因子 + 失败因子）

| 文件 | 业务含义 | 价值 |
|------|---------|------|
| `docs/champion_factors_catalog.md` | 6 组 69 个经过多周期验证的冠军因子（A-F 组），含表达式/IC/Sharpe/经济解释 | **正样本核心** |
| `failure_kb/schema.py` + `kb.py` | 失败因子知识库（SQLite 存储） | **负样本核心** |
| `data_cache/temp/mining/champions/` | 100+ 批历史挖掘结果目录 | 正样本原始数据 |
| `factors/expression/functions.py` | 74 个算子的实现本身也是知识 | 算子签名/参数/文档 |

**业务里程碑**：`functions.py` 加 `__all__` + JSON Schema 导出。`failure_kb` 默认路径合规。冠军目录 A 组补全经济直觉结构化，B-F 组开始标注。

**训练用途**：
- DSL → 教模型"有哪些算子用来搭因子"
- 冠军因子 → 教模型"什么样的因子是好的 + 它背后的经济逻辑"
- 失败因子 → 教模型"什么样的因子是坏的 + 它死在哪"

---

### 模块 4：CLI 命令

**业务范围**：用户通过 CLI 与系统交互的完整接口。

| 文件 | 命令 | 业务含义 |
|------|------|---------|
| `cli_commands/research.py` | `analysis-v2 research` | 因子挖掘、周度流水线、报告 |
| `cli_commands/data.py` | `analysis-v2 data` | 数据源列表、适配器、数据同步 |
| `cli_commands/backtest.py` | `analysis-v2 backtest` | 回测、组合优化、风控 |
| `cli_commands/factor/` (4 文件) | `analysis-v2 factor` | 因子计算/评估/元数据/报告 |
| `cli_commands/evaluation.py` | `analysis-v2 eval` | 评估命令 |
| `cli_commands/cmd_unified.py` | `analysis-v2 batch` | 批量评估 |
| `cli_commands/signal.py` | `analysis-v2 signal` | 信号检测 |
| `cli_commands/timing.py` | `analysis-v2 timing` | 择时引擎 |
| `cli_commands/pool.py` | `analysis-v2 pool` | 股票池列表 |
| `cli_commands/external.py` | `analysis-v2 external` | 外部因子导入 |
| `cli_commands/news.py` | `analysis-v2 news` | 新闻概念 |
| `cli_commands/viz.py` | `analysis-v2 viz` | 可视化 |
| `cli_commands/alpha_lab.py` | `analysis-v2 alpha-lab` | ML 因子实验 |

**业务里程碑**：所有子命令统一 `run(args, ctx) -> CommandResult` 协议。

**训练用途**：教模型"用户说 X → 选哪个 CLI 命令 → 填什么参数 → 产物在哪"。

---

### 模块 5：数据获取与清洗

**业务范围**：从各个数据源（akshare、tushare、baostock 等）拉取数据，统一格式，存储。

**注意**：**不是**所有 adapter 的实现细节都要训练模型。核心要学的是"有什么数据可用、标准格式是什么、从哪拿"。

| 文件 | 业务含义 |
|------|---------|
| `data/normalize.py` | **入参/出参规范**（11 个数据源共用的入参 8 个字段、出参 10 个字段） |
| `data/provider_registry.py` | 数据源注册表：每个 adapter 支持什么数据类型 |
| `data/router.py` | 多源路由：根据数据类型自动选最优源 |
| `data/abstract_data_source.py` | 数据源的抽象基类 |
| `data/storage.py` | 持久化存储读取 |
| `data/session_cache.py` | 会话级缓存 |
| 11 个 adapter 文件 | 实现细节（抽接口，不代码进训练集） |

**业务里程碑**：引入 `DataAdapter` Protocol，11 个 adapter 统一接口。

**训练用途**：教模型"什么数据（行情/财务/宏观/资金流）可以从哪拿（akshare/tushare/baostock/…）、格式是什么"。

---

## 2. 5 个模块中哪些是"可沉淀基座" vs "训练数据"

这是本路线图最重要的区分。**基座**和**训练数据**是两回事：

| 评估维度 | 基座（冻结不动） | 训练数据（抽到 JSONL 里） |
|---------|----------------|-----------------------|
| 目标 | 模型可稳定调用 | 模型可学习 |
| 形式 | Python 代码 + 稳定接口 | JSONL / Markdown |
| 变动频率 | 几乎不变 | 持续增长 |
| 接口要求 | Protocol + SemVer + contract test | 无接口要求 |
| 示例 | `unified_types.FactorSpec` | 冠军因子目录、失败因子记录、CLI 调用轨迹 |

### 模块 1：因子评估

| 基座 | 训练数据 |
|------|---------|
| `unified_types.py` 的 `FactorSpec` / `FactorCertificate` dataclass | 评估流程的"输入→Gate 序列→输出"JSONL |
| `core/ic_core.py` 的 `rank_ic()` / `pearson_ic()` | 评估历史中的 IC 数值和判定结论 |
| `report_builder.py` 的报告模板 | 历史评估报告（`output/reports/`） |

### 模块 2：已有因子

| 基座 | 训练数据 |
|------|---------|
| 因子类的基类接口（`factors/base.py`） | 每个因子的 metadata 抽 JSONL：`{name, category, direction, formula, doc}` |
| 因子注册表 | 因子之间的相关性、分组关系（`family_map.json`） |

### 模块 3：因子生成框架 + 因子知识

| 基座 | 训练数据 |
|------|---------|
| `functions.py` 的 74 个算子签名 | 算子签名 JSONL（`{name, params, returns, doc}`）|
| `lexer.py`/`parser.py`/`compiler.py` 的语法规则 | DSL 语法文档（`docs/api/dsl_functions.json`）|
| `failure_kb/schema.py` 的 database schema | **失败因子记录**：`(expression, failure_reason, failing_gates, metrics)` → JSONL |
| — | **冠军因子记录**：`(expression, group, economic_intuition, ic, sharpe)` → JSONL |

### 模块 4：CLI 命令

| 基座 | 训练数据 |
|------|---------|
| 子命令名 + argparse 参数定义 | CLI 调用轨迹 JSONL：`{user_intent, command, params, output_artifacts}` |

### 模块 5：数据获取与清洗

| 基座 | 训练数据 |
|------|---------|
| `normalize.py` 的入参/出参规范 | 数据源注册 JSONL：`{data_source, supported_types, output_format}` |
| `DataAdapter` Protocol | — |

---

## 3. 基座冻结现状 + 还差的工作

### 3.1 每个模块的冻结缺口

#### 模块 1：因子评估

| 基座项 | 现状 | 冻结条件 | 缺口 |
|-------|------|---------|------|
| `FactorSpec` / `FactorCertificate` | 定义在 `unified_types.py`，但 `types.py`(399) 有另一份 | `types.py` → 并入 `unified_types.py`，删 `types.py` | **重复定义** |
| `unified.py` 单一入口 | `core.py`(333) / `full_evaluator.py`(347) / `fast_batch_evaluator.py`(610) 并存 | 3 个入口→全部走 `unified.py` | **4 入口并存** |
| `core/ic_core.py` 唯一 IC 源 | `ic_stability.py` / `neutralized_ic.py` / `scoring.py` 自己写 IC | 强制所有评估入口只用 `core/ic_core.py` | **IC 计算分散** |

#### 模块 2：已有因子

| 基座项 | 现状 | 冻结缺口 |
|-------|------|---------|
| 因子基类接口 | `factors/base.py` 有定义 | 缺 `Factor` Protocol，基础因子/表达式因子/复合因子签名不统一 |
| 因子 metadata 导出 | 67 个文件，无结构化导出 | 缺自动脚本抽因子名/分类/方向/doc |

#### 模块 3：因子生成框架 + 因子知识

| 基座项 | 现状 | 冻结缺口 |
|-------|------|---------|
| 74 个算子签名 | `functions.py` | **已加 `__all__`**，缺 JSON Schema 导出 |
| DSL 语法 | `lexer/parser/compiler/safe_eval.py` | 无语法文档 |
| `failure_kb` DB 路径 | 当前默认 `data/failure_kb.db` | **路径不符** `AGENTS.md` 规范（应为 `data_cache/.../failure_kb/`） |
| 冠军因子目录 | `docs/champion_factors_catalog.md` | A 组完整，B-F 组缺经济直觉字段 |

#### 模块 4：CLI 命令

| 基座项 | 现状 | 冻结缺口 |
|-------|------|---------|
| 子命令名 + 参数 | 每个 `cli_commands/*.py` 有 `register(subparsers)` | 缺统一 `run(args, ctx) -> CommandResult` 协议 |

#### 模块 5：数据获取与清洗

| 基座项 | 现状 | 冻结缺口 |
|-------|------|---------|
| 入参/出参规范 | `data/normalize.py` 有文档且遵循了 | 缺 `DataAdapter` Protocol |
| 数据源注册 | `data/provider_registry.py` 有 | 缺结构化导出为 JSON |

### 3.2 所有模块共同缺的

| 缺口 | 影响 |
|------|------|
| 无 SemVer / deprecation policy | 改一行就破下游 |
| 无 contract test | 跨入口 IC 可能不一致 |
| 无 `__all__` / `__public_api__` 标记 | 内部函数与公开函数混在一起 |
| 无 `MANIFEST.md` | 模块输入/输出/依赖/性能特征不透明 |
| 无 JSON Schema 导出 | 模型无法以标准格式读取数据契约 |

---

## 4. 训练数据集生成方案

### 数据源 VS 训练目标

| 训练目标 | 需要的训练数据 | 数据源 |
|---------|--------------|-------|
| 因子挖掘 | 正样本：冠军因子（表达式+经济直觉+验证证据） | `docs/champion_factors_catalog.md` + `data_cache/temp/mining/champions/` |
| | 负样本：失败因子（表达式+失败原因+死在哪个 gate） | `failure_kb/`（需先回填历史数据） |
| | 算子知识：74 个 DSL 算子签名和用法 | `factors/expression/functions.py` |
| 端到端策略 | CLI 调用轨迹（用户意图→命令→参数→产物） | `cli_commands/*.py`（人工/自动合成） |
| | 评估流程（输入因子→评估步骤→输出证书） | `evaluation/unified.py` + `unified_types.py` |
| 探索新想法 | 已有因子知识（60+ 因子名+分类+逻辑） | `factors/*.py`（67 文件） |
| | 数据源知识（什么数据从哪拿、格式） | `data/normalize.py` + `provider_registry.py` |
| 失败诊断与修复 | 失败因子（表达式+症状+根因+修复建议） | `failure_kb/`（同上，核心负样本） |
| | Gate 门知识（每道 Gate 的判断逻辑） | `evaluation/gates/*.py`（但不在 5 模块中） |

### 4 条流水线（只使用 5 个模块的数据源）

**流水线 1：失败因子 JSONL（负样本核心）**

源：`failure_kb/` + `factors/expression/functions.py`

```json
{
  "id": "fail_20260512_001",
  "expression": "rank(ts_corr(close, volume, 20))",
  "operators_used": ["rank", "ts_corr"],
  "universe": "csi500",
  "symptom": "OOS Sharpe=0.12, IS Sharpe=1.85",
  "metrics": {"ic_mean": 0.018, "ic_ir": 0.42, "oos_sharpe": 0.12},
  "failing_gates": ["高共线性", "过拟合"],
  "root_cause": "与 size 动量因子共线、OOS 完全塌陷",
  "fix_applied": "加 shrinkage alpha=0.3"
}
```

**流水线 2：冠军因子 JSONL（正样本核心）**

源：`docs/champion_factors_catalog.md` + `data_cache/temp/mining/champions/`

```json
{
  "id": "champion_A1",
  "group": "A 均线差值",
  "expression": "(ma_5 - ema_20)",
  "direction": "short",
  "economic_intuition": "MA 反应慢 EMA 反应快，差值>0 价格已超跌",
  "metrics": {"ic_ir": -1.41, "oos_sharpe": 10.85},
  "caveats": ["IS 强 OOS 待验证", "换手率高"],
  "do_not_use_in": ["hs300"]
}
```

**流水线 3：因子目录 JSONL（因子知识索引）**

源：`factors/*.py`（67 个文件）

```json
{
  "id": "factor_momentum_20",
  "name": "动量_20日",
  "category": "momentum",
  "calculation": "close(-20)/close(-1) - 1",
  "direction": "long",
  "economic_intuition": "过去 20 日涨幅越高→未来越可能继续涨",
  "valid_universes": ["csi500", "hs300"],
  "risks": ["股灾时动量 crash"]
}
```

**流水线 4：CLI 轨迹 JSONL（工具调用语料）**

源：`cli_commands/*.py`

```json
{
  "id": "cli_factor_eval_001",
  "intent": "想知道 'ma_5 - ema_20' 在中证 500 的 IC",
  "command": "analysis-v2 factor eval --expression 'ma_5 - ema_20' --universe csi500 --start 2023-01-01",
  "key_params": {"expression": "ma_5 - ema_20", "universe": "csi500", "start": "2023-01-01"},
  "output_artifacts": ["data_cache/factors/eval_*.parquet"],
  "interpretation": "IC IR 绝对值 > 0.5 强信号，分位收益 Q5-Q1 需单调"
}
```

---

## 5. 5 阶段路线图

### Phase 0 — 评估收敛（模块 1 的冻结前置）

**目标**：评估入口从 4→1，IC 源统一到 `core/ic_core.py`

- `types.py` → 并入 `unified_types.py`，删 `types.py`
- `core.py` / `full_evaluator.py` / `fast_batch_evaluator.py` → 收敛到 `unified.py`
- `ic_stability.py` / `neutralized_ic.py` / `scoring.py` 的 IC 计算 → 全部走 `core/ic_core.py`

**验证**：`analysis-v2 factor eval` / `analysis-v2 research eval` / `analysis-v2 batch eval` 都走同一个 `UnifiedEvaluator`

### Phase 1 — DSL + failure_kb 接口完善（模块 3 的冻结前置）

**目标**：74 个算子有 `__all__` 和 JSON Schema，failure_kb 路径合规

- `factors/expression/functions.py` 已加 `__all__`（列出 74 个公开函数）
- 写 `scripts/export_dsl_schema.py` → 输出 `docs/api/dsl_functions.json`
- 修 `failure_kb/kb.py:13` 默认路径为 `data_cache/audit/../failure_kb/kb.db`

**验证**：`python -c "from analysis_v2.factors.expression.functions import __all__; print(len(__all__))"` 输出 74

### Phase 2 — 因子知识结构化（模块 2+3 的训练数据生成）

**目标**：67 个因子 + 冠军库 + 失败库 → JSONL

- **已写** `scripts/training/build_factor_catalog.py`：遍历 `factors/*.py` 抽 metadata → `train_v0/factors.jsonl`
- 写 `scripts/training/build_champion_dataset.py`：解析冠军目录 → `train_v0/champions.jsonl`
- 写 `scripts/training/build_failure_dataset.py`：从 failure_kb 抽 → `train_v0/failures.jsonl`
- 补 `docs/champion_factors_catalog.md` B-F 组的经济直觉字段

**验证**：3 个 JSONL 文件齐全，每个至少 30+ 条

### Phase 3 — CLI 轨迹数据集（模块 4 的训练数据生成）

**目标**：50+ 条 CLI 调用轨迹

- 写 `scripts/training/build_cli_traj_dataset.py`：人工/自动合成 50-100 条典型调用
- 同步引入 `run(args, ctx) -> CommandResult` 协议

**验证**：`train_v0/cli_trajs.jsonl` 有 50+ 条

### Phase 4 — 基座冻结发布

**目标**：5 个模块的基座接口打 v1.0 SemVer，加上 contract test

- `evaluation/unified_types.py`、`factors/expression/functions.py`、`cli_commands/*.py`、`data/normalize.py` 标 `v1.0`
- 写 `tests/test_contract.py`：检验 `FactorSpec` / `FactorCertificate` / `run()->CommandResult`
- 写 `CHANGELOG.md`
- 用 v0 数据集微调模型

**验证**：`pytest tests/test_contract.py` 全部通过。模型在 holdout 集上失败诊断 F1 > 0.6

---

## 6. 本周可启动的 3 个动作

### 动作 1：修 `failure_kb/kb.py` 默认路径（模块 3，15 分钟）

```python
# analysis_v2/failure_kb/kb.py:13
# 现有：db_path="data/failure_kb.db"
# 改为：
from analysis_v2.core.config import TEMP_FAILURE_KB_DIR
DEFAULT_DB_PATH = str(TEMP_FAILURE_KB_DIR / "kb.db")
```

### 动作 2：给 `factors/expression/functions.py` 加 `__all__`（模块 3，半天）

已加 `__all__`（列出 74 个公开函数），让 `import *` 和 `len(__all__)` 可用。

### 动作 3：写 `scripts/training/build_factor_catalog.py`（模块 2，半天）

遍历 `factors/` 下 67 个文件，反射抽因子名/类别/doc → `train_v0/factors.jsonl`

---

## 附录：被排除的模块及原因

| 模块 | 排除原因 |
|------|---------|
| `evaluation/gates/` (10 个 Gate 文件) | 没有独立业务语义，是"因子评估流程"的内部步骤 |
| `mining/` (genetic/robust_miner/orchestrator/…) | 算法还在演化，接口和流程都不稳定 |
| `ml/` (v2/v3/v4/alpha_lab) | 4 代并存未收敛 |
| `backtesting/`、`signals/`、`timing_engine/` | 边界尚未理清 |
| `evaluation/strategy_lifecycle/` | 晋升规则已定义但未执行，无真实数据 |
| `core/lock.py`、`core/parallel.py`、`core/logging_config.py` 等 | 辅助基础设施，无业务语义 |
| `data_download/` | 下载工具，非业务知识 |
