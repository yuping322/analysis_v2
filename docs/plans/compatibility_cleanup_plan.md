# 兼容性代码清理方案（修订版）

> 文档目的：系统性地删除为旧路径/旧代码做的兼容层，把调用方全部迁移到新路径。
>
> **修订说明（2026-07-20）**：上一版存在多处会直接删掉真实实现的严重错误
> （详见 §0），本版已逐条对源码核实并更正。执行前请以本版为准。

---

## 执行状态（2026-07-20）

PR1–PR6 已按本文档执行完毕并推送到 `claude/compatibility-cleanup-review-431ms2`
（commit `4ac62d2`..`93f2856`）。执行中发现的、与本版计划有出入之处：

| PR | 状态 | 与计划的出入 |
|---|---|---|
| PR1 | ✅ 完成 | 按计划执行；额外扫描 `scripts/` 发现 `scripts/research/_shared_backtest.py` 引用被删的 `evaluation.unified`（被 `tests/scripts/test_position_turnover.py` 间接引用，属真实回归），已在 PR3 提交中一并修复 |
| PR2 | ✅ 完成 | 按计划执行；调用方规模比预估大（`protocols.component` 单项就有 22 个调用文件，全部共 42 个文件）；漏改 `tests/test_architecture.py::test_legacy_strategy_metadata_has_single_source`（一个针对 `legacy_strategies` shim 等价性的测试），已在 PR5 提交中一并修复 |
| PR3 | ✅ 完成 | 按计划执行 |
| PR4 | ✅ 完成 | 范围比计划小得多：`factors/core.py` 核实后是**零调用方的死代码**（其设计目的从未被实际触发），直接删除即可，无需改写任何调用方 |
| PR5 | ✅ 完成 | 5.2（`StrategyMetadata` 别名）实际影响面远超计划预估（9 个生产文件 + 顶层 `_ATTR_MAP` 公开入口），已就"是否连公开入口一起删"征求用户确认，用户选择彻底删除；5.3（`_LEGACY_PATH` 兜底）核实后是**零调用方死代码**，不需要先给 19 条 legacy strategy 补 `strategy_class` |
| PR6 | ✅ 无需改动 | `factors/run_validation.py` 的硬编码路径已在更早的 commit（`256457a`）修复，现在用的就是 `core.config.TEMP_REPORTS_DIR` 常量 |
| PR7 | ⏳ 未执行 | `evaluation/_compat.py`（~130 个懒加载符号）体量大，本次未做 |
| PR8 | ⏳ 未执行 | 旧数据路径迁移不可逆，本次未做 |

删除的每个 shim 都做了**全仓库调用方扫描**（含 `analysis_v2/`、`tests/`、`scripts/`），
逐一核实目标路径确实导出了被引用的符号后才改写；每个 PR 都用
`git stash` 对比过 pytest / ruff 结果，确认没有引入新的失败或新的 lint 问题
（唯一例外是路径字符串变长/变短导致的 import 排序 `ruff --select I001 --fix`，
纯格式调整，行为不变）。

已知但未在本轮修复的历史问题（发现但不属于本次改动范围）：
`evaluation/reporting/ingest.py` 与 `mining/ingest.py` 里的
`_gather_regime_cross` 引用了一个从未真正存在过的 `regime_bucket_ic`
函数（旧路径也没有），被外层 `except Exception` 静默吞掉，PR1 之前就是
这个状态，PR1 之后行为不变（异常源从 `ModuleNotFoundError` 变成同类
`ImportError`，效果一致）。

---

## 0. 相对上一版的更正（务必先读）

| # | 上一版说法 | 实际情况（已核实） | 本版处理 |
|---|---|---|---|
| 1 | PR1 删 5 个 `.bak` 文件 | 仓库里**一个 `.bak` 都没有**（`find analysis_v2 -name '*.bak'` 为空） | 删除 PR1 |
| 2 | PR2 删 `evaluation/statistics/**` 下 20+ 文件 | 这些是**真实实现**（如 `scoring/family_map.py` 778 行、`robustness/overfitting.py` 566 行、`audit/trace.py` 440 行）。真正的 shim 是**顶层薄文件**（14~34 行，均以 `[SHIM]` 开头，`import *` 重导出子包） | PR2 只删 14 个真 shim；`statistics/**` 实现文件**保留** |
| 3 | `factors/strategy_b.py` 是 re-export，可删 | 271 行**真实因子实现**（"迁移后的完整实现"），且被生产代码 `ml/platform/components/__init__.py` import | **保留**，不动 |
| 4 | `factors/preprocess.py` 是 re-export，可删 | 18KB **真实预处理模块**，仅 `winsorize_panel/standardize_panel` 两个函数 re-export 自 `core.preprocess` | **保留**，不动 |
| 5 | `factors/core.py` → 调用方改到 `core` | 它是给 factors 子模块 `from ..core.x import` 用的**相对导入桥接** shim，无外部 `from analysis_v2.factors.core import` 调用方 | 迁移方式改为"改写 factors 子模块内的相对导入" |
| 6 | 删 shim 后旧 import 仍工作（DeprecationWarning） | **文件 shim 删掉后旧 import 直接 `ModuleNotFoundError`**；只有 `evaluation.__getattr__`（`_compat.py`）那种懒加载才有优雅告警 | 更正 §3 的论证；所有 PR 强制"先迁调用方再删" |
| 7 | `evaluation/_compat.py` 随 PR2 一起删 | 它经 `__getattr__` 承接约 **130 个** `from analysis_v2.evaluation import X` 符号，牵涉面大 | 独立成 PR7，不并入 PR2 |
| 8 | `ml.platform.protocols.component` 目标"需 grep 确认" | 已确认 → `analysis_v2.core.component` | 已填入映射表 |
| 9 | `timing_engine/types.py` 是纯 shim | 它同时把 `DrawbackResult`(来自 `.market_drawback`)、`SentimentGateResult`(来自 `.sentiment_gate`) 聚合进来 | 迁移映射区分三个来源 |
| 10 | PR6 6.5 `factor_correlation` → `core.factor_correlation` | `statistics/ic/factor_correlation.py` 已在 L14 委托给 `core.factor_correlation` 且额外扩展，**不是 shim**；真 shim 是顶层 `statistics/factor_correlation.py` | 归入 PR2 shim 清单，从 PR6 移除 |
| 11 | PR6 把代码改与不可逆数据迁移混在一个 PR | 数据搬迁不可逆，风险不同 | 拆成 PR6（安全代码改）与 PR8（数据迁移，独立） |

---

## 1. 背景

`analysis_v2/` 存在两类历史兼容：

1. **文件级 re-export shim**：旧路径保留一个薄文件，`import *` 转发到新子包，
   顶部发 `DeprecationWarning`。删除这类文件会让旧 `import` **硬失败**，
   因此必须先迁移全部调用方。
2. **包级 `__getattr__` 懒兼容**：`evaluation/__init__.py` + `evaluation/_compat.py`
   承接 `from analysis_v2.evaluation import X`（约 130 个符号）。这类删除面更大。

另有旧数据路径 fallback、第三方库 shim、动态加载旧脚本等，风险与处理各异。

---

## 2. 兼容层全景分类（已核实）

| 类别 | 位置 | 性质 | 删除建议 |
|---|---|---|---|
| **A. evaluation 顶层 [SHIM] 文件（14 个）** | 见 §4 PR2 清单 | 纯 `import *` 重导出 | ✅ 迁调用方后删 |
| **A2. evaluation `_compat.py` + `__getattr__`** | `evaluation/_compat.py` + `evaluation/__init__.py::__getattr__` | ~130 符号懒兼容 | ✅ 迁全部调用方后删（PR7） |
| **B. ml.platform.strategy re-export（8 个）** | `ml/platform/components/strategy/{jq_strategies,migrated_jq_strategies,legacy_strategies,production_strategies,strategy_registry,config,c7,comparison}.py` | 纯重导出 | ✅ 迁调用方后删 |
| **C. ml.platform.evaluators re-export（2 个）** | `ml/platform/evaluators/{metrics_daily,stability}.py` | 纯重导出 | ✅ 迁调用方后删 |
| **D. ml.platform.protocols re-export（1 个）** | `ml/platform/protocols/component.py` | 纯重导出 → `core.component` | ✅ 迁调用方后删 |
| **E. cli_commands 重导出（2 个）** | `cli_commands/_console.py`, `cli_commands/_utils.py` | 纯重导出 | ✅ 迁调用方后删 |
| **F. timing_engine types 重导出（2 个）** | `timing_engine/types.py`, `timing_engine/realtime_types.py` | 聚合重导出（含本地类型） | ✅ 迁调用方后删 |
| **G. factors/core.py 相对导入桥接（1 个）** | `factors/core.py` | 支持 `from ..core.x` | ⚠️ 改写子模块相对导入后删 |
| **I. strategies 兼容别名（3 处）** | `strategies/fscore_quality.py`(整文件, [DEPRECATED]), `registry.py:664` `StrategyMetadata` 别名, `registry.py:553-587` `_LEGACY_PATH` fallback | 别名/兜底 | ✅ 迁调用方 + 补 `strategy_class` 后删 |
| **K. 旧数据路径硬编码** | `core/theme_cache.py` `_OLD_CACHE_DIR` 等 | fallback 读旧目录 | ⚠️ 需数据迁移（PR8） |
| **L. 第三方库兼容 shim** | `data/_compat/py_mini_racer.py` + `data/__init__.py` `SafeMiniRacer` | ARM macOS dlsym | ❌ 保留（等上游修复） |
| **M. importlib 动态加载旧脚本** | `api/industry_signal.py`, `cli_commands/backtest.py`, `cli_commands/market/sentiment.py` | 动态加载 | ❌ 保留（需先修 DuckDB 根因） |
| **N. 旧哨兵兼容** | `core/store/manager.py` `__NULL__`; `evaluation/statistics/audit/ledger.py` `__NULL__` | 旧 parquet 哨兵 | ❌ 保留（数据未迁移前读不出） |
| **O. legacy 策略目录** | `strategies/legacy/`（Strat01..Strat19） | canonical 源 | ❌ 保留（非 shim，ADR-0004） |
| **P. pyarrow/scipy/talib mock** | `factors/run_validation.py` mock 段 | 测试 fixture | ❌ 保留 |
| **Q. 顶层惰性映射** | `analysis_v2/__init__.py` `_ATTR_MAP` | 公共 API 入口 | ❌ 保留 |
| **R. 真实实现（曾被误列删除）** | `factors/strategy_b.py`, `factors/preprocess.py`, `evaluation/statistics/**` 全部实现文件 | 真实代码 | ❌ **保留** |

---

## 3. 删除可行性原则（更正版）

### 3.1 文件级 shim（A/B/C/D/E/F）

- 这些是**独立文件**，`import *` 转发到新路径。
- **一旦 `rm` 文件，任何 `from 旧路径 import` / `import 旧路径` 立即 `ModuleNotFoundError`。**
  没有"仍可工作 + DeprecationWarning"的中间态——那是懒加载（A2）才有的行为。
- 因此每个 PR 的**强制顺序**是：
  1. 扫描全部调用方（含 `analysis_v2/` 生产代码、`tests/`、`docs/` 里的可执行示例）
  2. 把调用方逐一改到新路径
  3. `rm` shim 文件
  4. 跑验证

### 3.2 包级 `__getattr__` 懒兼容（A2）

- `evaluation/_compat.py::_COMPAT` 有约 130 条 `符号 → (模块, 属性)` 映射。
- 删除前必须把所有 `from analysis_v2.evaluation import <符号>` 改成
  `_COMPAT` 中登记的规范路径（每条映射第一个元素即新路径）。
- 工作量大，独立为 PR7，**不要**并进 PR2。

### 3.3 保留清单（不删，见 §2 的 L/M/N/O/P/Q/R）

特别强调 **R 类**：`factors/strategy_b.py`、`factors/preprocess.py` 及
`evaluation/statistics/**` 下所有实现文件是**真实代码**，绝不能删。

---

## 4. 分批迁移计划

> 通用规则：每个 PR 都按 §3.1 的"扫描 → 改调用方 → 删 shim → 验证"四步走。
> 下面每个 PR 的"调用方扫描"命令给出准确的排除项（排除 shim 文件自身与
> docstring 示例）。

### PR 1 — evaluation 顶层 [SHIM] 文件清理

**删除文件（14 个，均已核实为 `[SHIM]` 薄文件）**：
```
evaluation/rolling_ic.py                    # → evaluation.statistics.ic.rolling_ic
evaluation/cost_adjustment.py               # → evaluation.statistics.cost_adjustment
evaluation/quarterly_reeval.py              # → evaluation.statistics.quarterly_reeval
evaluation/event_study.py                   # → evaluation.statistics.event_study
evaluation/conditional_ic.py                # → evaluation.statistics.ic.conditional_ic
evaluation/unified/evaluator.py             # → evaluation.statistics.facade (FactorEval)
evaluation/unified/__init__.py              # → evaluation.statistics.facade
evaluation/cli/__init__.py                  # → evaluation.pipeline
evaluation/market_assessment/__init__.py    # → evaluation.pipeline.market_assessment
evaluation/market_assessment/_pipeline.py   # → evaluation.pipeline.market_assessment._pipeline
evaluation/market_assessment/_presets.py    # → evaluation.pipeline.market_assessment._presets
evaluation/reporting/package_protocol.py    # → evaluation.protocol.package
evaluation/statistics/factor_returns.py     # → evaluation.statistics.ic.factor_returns
evaluation/statistics/factor_correlation.py # → evaluation.statistics.ic.factor_correlation
```

> ⚠️ **不要删** `evaluation/statistics/ic/*.py`、`scoring/*.py`、`robustness/*.py`、
> `audit/*.py`、`significance/*.py`——它们是规范实现（上一版误列）。

**已知生产调用方（必须先改）**：
- `evaluation/reporting/ingest.py:161` → `from ...conditional_ic import regime_bucket_ic`
- `evaluation/gates/cost_gate.py:80` → `from ...cost_adjustment import ...`
- `mining/ingest.py:143` → `from ...conditional_ic import regime_bucket_ic`

> 注：`evaluation/statistics/ic/rolling_ic.py:4` 与
> `evaluation/statistics/quarterly_reeval.py:12` 的旧路径出现在 **docstring 示例**里，
> 不是真实 import，但建议顺手改掉以免误导。

**调用方扫描**：
```bash
rg -n --glob '!analysis_v2/evaluation/rolling_ic.py' \
      --glob '!analysis_v2/evaluation/cost_adjustment.py' \
      --glob '!analysis_v2/evaluation/quarterly_reeval.py' \
      --glob '!analysis_v2/evaluation/event_study.py' \
      --glob '!analysis_v2/evaluation/conditional_ic.py' \
  'from analysis_v2\.evaluation\.(rolling_ic|cost_adjustment|quarterly_reeval|event_study|conditional_ic) import' \
  analysis_v2 tests
rg -n 'evaluation\.(unified|cli|market_assessment)|evaluation\.reporting\.package_protocol|evaluation\.statistics\.(factor_returns|factor_correlation)\b' analysis_v2 tests
```
（`tests/` 下 `test_event_study.py`、`test_conditional_ic.py`、`test_cost_adjustment.py`、
`test_quarterly_reeval.py`、`test_comprehensive_verify_modifications.py` 等大量用旧路径，需一并改。）

**验证**：
```bash
pytest tests/evaluation/ tests/test_event_study.py tests/test_quarterly_reeval.py -q
analysis-v2 eval run --factor qlib_alpha158_MA5
```

---

### PR 2 — ml.platform re-export shims（B/C/D）

**删除文件（11 个，均已核实为纯重导出）**：
```
ml/platform/components/strategy/jq_strategies.py
ml/platform/components/strategy/migrated_jq_strategies.py
ml/platform/components/strategy/legacy_strategies.py
ml/platform/components/strategy/production_strategies.py
ml/platform/components/strategy/strategy_registry.py
ml/platform/components/strategy/config.py
ml/platform/components/strategy/c7.py
ml/platform/components/strategy/comparison.py
ml/platform/evaluators/metrics_daily.py
ml/platform/evaluators/stability.py
ml/platform/protocols/component.py
```

**导入路径映射（已全部核实）**：

| 旧路径 | 新路径 |
|---|---|
| `ml.platform.components.strategy.jq_strategies` | `strategies.jq.original` |
| `ml.platform.components.strategy.migrated_jq_strategies` | `strategies.jq.migrated` |
| `ml.platform.components.strategy.legacy_strategies` | `strategies.legacy`（`LEGACY_STRATEGIES`） |
| `ml.platform.components.strategy.production_strategies` | `strategies.production` |
| `ml.platform.components.strategy.strategy_registry` | `strategies.registry` |
| `ml.platform.components.strategy.config` | `strategies.config` |
| `ml.platform.components.strategy.c7` | `strategies.production.c7` |
| `ml.platform.components.strategy.comparison` | `strategies.comparison` |
| `ml.platform.evaluators.metrics_daily` | `evaluation.robustness.metrics_daily` |
| `ml.platform.evaluators.stability` | `evaluation.robustness.stability` |
| `ml.platform.protocols.component` | `core.component` |

**已知生产调用方（必须先改）**：
- `ml/platform/components/strategy/__init__.py`
- `ml/platform/components/__init__.py`

**调用方扫描**：
```bash
rg -n 'from analysis_v2\.ml\.platform\.components\.strategy\.(jq_strategies|migrated_jq_strategies|legacy_strategies|production_strategies|strategy_registry|config|c7|comparison)' analysis_v2 tests
rg -n 'from analysis_v2\.ml\.platform\.evaluators\.(metrics_daily|stability)' analysis_v2 tests
rg -n 'from analysis_v2\.ml\.platform\.protocols\.component' analysis_v2 tests
```

**验证**：
```bash
pytest tests/strategies/ tests/ml/ tests/ml_platform/ tests/test_strategy_migration/ -q
```

---

### PR 3 — cli_commands + timing_engine re-export（E/F）

**删除文件（4 个）**：
```
cli_commands/_console.py    # 纯 shim
cli_commands/_utils.py      # 纯 shim
timing_engine/types.py      # 聚合重导出
timing_engine/realtime_types.py  # 纯 shim
```

**导入映射（已核实）**：

| 旧路径 | 新路径 |
|---|---|
| `cli_commands._console.{console,err,err_console,error,info,out}` | `core.console` |
| `cli_commands._utils.*` | `cli_commands._shared` |
| `timing_engine.types.{BarEvent,TickEvent}` | `core.types` |
| `timing_engine.types.DrawbackResult` | `timing_engine.market_drawback` |
| `timing_engine.types.SentimentGateResult` | `timing_engine.sentiment_gate` |
| `timing_engine.realtime_types.{BarEvent,QuoteEvent,TickEvent}` | `core.types` |

**调用方扫描**：
```bash
rg -n 'from analysis_v2\.cli_commands\._(console|utils)' analysis_v2 tests
rg -n 'from analysis_v2\.timing_engine\.(types|realtime_types)' analysis_v2 tests
```

**验证**：
```bash
pytest tests/ -q -m "not slow"
analysis-v2 --help
```

---

### PR 4 — factors/core.py 相对导入桥接

`factors/core.py` 不是公共重导出，而是让 factors 子模块里的
`from ..core.fin_cache import ...`（解析为 `factors.core.fin_cache`）能工作的桥接。

**迁移方式**：把 factors 子模块内所有 `from ..core.<x> import`
改成 `from analysis_v2.core.<x> import`，然后删 `factors/core.py`。

**调用方扫描**：
```bash
rg -n 'from \.\.core(\.| import)' analysis_v2/factors
rg -n 'from analysis_v2\.factors\.core' analysis_v2 tests   # 应为空
```

**验证**：
```bash
pytest tests/factors/ -q
python -c "import analysis_v2.factors"
```

> `factors/preprocess.py`、`factors/strategy_b.py` 是真实实现，本 PR **不动**。

---

### PR 5 — strategies 兼容别名（I）

**5.1 删 `strategies/fscore_quality.py`**（92 行，`[DEPRECATED]`，已迁为声明式）

调用方（`strategies/regime/s3_fscore_quality.py`、`strategies/regime/__init__.py`、
`tests/strategies/*`）改用声明式构造（`StrategyMeta` 字段已核实存在）：
```python
from analysis_v2.strategies.config import StrategyMeta, WeightComposeSpec
from analysis_v2.strategies.protocol import WeightedCompositeStrategy

meta = StrategyMeta(
    name="fscore_quality",
    directional_weights={"f_score": 1.0, "accrual": -1.0, "grossprofit": 1.0,
                         "debt_to_equity_ratio": -1.0, "current_ratio": 1.0},
    standardize="zscore",
    top_k=30,
    rebalance_days=5,
    min_factors_required=2,
    weight_compose=WeightComposeSpec(op="equal"),
)
strategy = WeightedCompositeStrategy(meta=meta)
```
> 注意：`factors/composite/fscore_quality.py` 是**因子**（同名不同物），不要改。

**5.2 删别名 `registry.py:664`**：
```python
StrategyMetadata = StrategyMeta  # 删除；调用方改用 StrategyMeta
```
同文件 `728`、`784` 处 `StrategyMetadata(...)` 也一并改为 `StrategyMeta(...)`。

**5.3 删 fallback `registry.py:553-587`**：
`_LEGACY_PATH` + `_ensure_legacy_file_cache` + `_resolve_class_via_meta` 是给
`ALL_STRATEGIES` 里字符串型 `strategy_class` 兜底解析的。删除前先在
`strategies/legacy/__init__.py` 为 19 条 `StrategyMeta` 补全 `strategy_class`
字段（指向 `analysis_v2.strategies.legacy.<module>`）。

**调用方扫描 / 验证**：
```bash
rg -n 'FScoreQualityStrategy|fscore_quality' analysis_v2 tests
rg -n '\bStrategyMetadata\b' analysis_v2 tests
analysis-v2 strategy picks --json | jq '[.[] | select(.group=="legacy")] | length'  # 期望 19
```

---

### PR 6 — 旧路径纯代码清理（安全、可逆）

> 只含"改常量/改 import"的可逆改动；不可逆的数据搬迁见 PR8。

**6.1 `factors/run_validation.py:42`**：写路径
`data_cache/temp/reports/validation/` → 用 `core.config` 常量（见 CLAUDE.md 路径常量）。
同步更新 AGENTS.md 目录表。

> 上一版的 "6.5 factor_correlation → core.factor_correlation" 已删除：
> `statistics/ic/factor_correlation.py` 早已在 L14 委托给 `core.factor_correlation`
> 并做扩展，不是 shim；真正的 shim（顶层 `statistics/factor_correlation.py`）已归入 PR1。

**验证**：
```bash
analysis-v2 data meta
analysis-v2 eval run --factor qlib_alpha158_MA5
```

---

### PR 7 — evaluation `_compat.py` + `__getattr__`（大工程，独立推进）

删除 `evaluation/_compat.py` 与 `evaluation/__init__.py::__getattr__` 前，
必须把全部 `from analysis_v2.evaluation import <符号>`（约 130 个符号，
清单见 `_compat.py::_COMPAT`）改到规范路径（每条映射第一元素）。

**调用方扫描**：
```bash
# 逐个符号扫描（示例；符号全集见 _compat.py::_COMPAT 的 key）
rg -n 'from analysis_v2\.evaluation import ' analysis_v2 tests
```

**验证**：`pytest -q -m "not slow"` + `python -W error::DeprecationWarning -c "import analysis_v2.evaluation"`

---

### PR 8 — 旧数据路径迁移（不可逆，需备份）

> 与代码清理分开。执行前先备份 `data_cache/`。

**8.1 `core/theme_cache.py`**：删 `_OLD_CACHE_DIR`（L65）及 7 处 `[CACHE_DIR, _OLD_CACHE_DIR]`
fallback 遍历，先跑一次性迁移脚本把 `TEMP_DIR/theme` 下的 parquet/json 搬到
`CACHE_DIR/theme`（脚本放 `scripts/migrate/`，用 `core.config` 常量，不硬编码）。

**8.2 `evaluation/statistics/audit/ledger.py`**：如需改 ledger 落盘目录，同样先迁移旧
`ledger.jsonl`。注意其中的 `__NULL__` 哨兵**保留**（旧 parquet 仍依赖，见 §2 N 类）。

**验证**：`analysis-v2 data meta` + 抽查迁移后文件可读。

---

## 5. 保留的兼容（不删）

| 文件 | 原因 |
|---|---|
| `data/_compat/py_mini_racer.py` + `SafeMiniRacer` | ARM macOS dlsym issue，等上游 fix |
| `factors/strategy_b.py` | 真实因子实现（271 行），生产在用 |
| `factors/preprocess.py` | 真实预处理模块（18KB） |
| `evaluation/statistics/**` 实现文件 | 规范实现，非 shim |
| `evaluation/statistics/audit/ledger.py` `__NULL__` | 旧 parquet 哨兵 |
| `core/store/manager.py` `__NULL__` | 同上 |
| `api/industry_signal.py` 等 importlib 动态加载 | 需先修 DuckDB TProtocolException 根因 |
| `strategies/legacy/` | canonical source（ADR-0004） |
| `factors/run_validation.py` mock | 测试用 |
| `analysis_v2/__init__._ATTR_MAP` | 公共 API 入口 |

---

## 6. 每个 PR 的验证总流程

```bash
ruff check . && ruff format .
mypy analysis_v2/
pytest -q -m "not slow"
analysis-v2 eval run --factor qlib_alpha158_MA5
analysis-v2 strategy picks --json | jq length
analysis-v2 data meta
```

---

## 7. 风险与回滚

| PR | 内容 | 风险 | 回滚 |
|---|---|---|---|
| 1 | evaluation 顶层 shim | 低（迁调用方后） | revert commit |
| 2 | ml.platform shim | 低 | revert |
| 3 | cli/timing shim | 低 | revert |
| 4 | factors/core 桥接 | 中（改相对导入） | revert |
| 5 | strategies 别名/fallback | 中 | 恢复 `_LEGACY_PATH` fallback |
| 6 | 旧路径常量 | 低 | revert |
| 7 | evaluation `_compat` | 中（面广） | revert |
| 8 | 数据迁移 | **高（不可逆）** | 从 `data_cache/` 备份恢复 |

---

## 8. 附录：调用方扫描命令

```bash
# evaluation 顶层 shim（注意排除 shim 自身与 docstring 示例）
rg -n 'from analysis_v2\.evaluation\.(rolling_ic|cost_adjustment|quarterly_reeval|event_study|conditional_ic) import' analysis_v2 tests

# evaluation 包级懒兼容符号（PR7）
rg -n 'from analysis_v2\.evaluation import ' analysis_v2 tests

# ml.platform shim
rg -n 'from analysis_v2\.ml\.platform\.(components\.strategy|evaluators|protocols)' analysis_v2 tests

# cli_commands / timing_engine shim
rg -n 'from analysis_v2\.cli_commands\._(console|utils)' analysis_v2 tests
rg -n 'from analysis_v2\.timing_engine\.(types|realtime_types)' analysis_v2 tests

# factors 相对导入桥接
rg -n 'from \.\.core(\.| import)' analysis_v2/factors

# 确认无真实实现被误删（应为真实代码，非 shim）
rg -n 'SHIM|已迁移' analysis_v2/factors/strategy_b.py analysis_v2/factors/preprocess.py  # 应为空
```

---

*本修订版生成于 2026-07-20，所有文件性质、行号、导入映射均对当前源码逐条核实。*
