# 兼容性代码清理方案

> 文档目的：系统性地删除为旧路径/旧代码做的兼容，全部迁移到新路径。

---

## 1. 背景

`analysis_v2/` 项目包含大量历史兼容层（compatibility shims），主要用于：

- **模块路径迁移**：evaluation、ml.platform、factors 等子包结构调整后留下的 re-export shim
- **旧数据路径回退**：旧的 `data_cache/...` 目录结构的 fallback 读取
- **第三方库兼容**：py_mini_racer ARM macOS dlsym 问题的 shim
- **动态加载旧脚本**：从 `docs/research/` 加载脚本的 hack

这些兼容层虽然在迁移期有价值，但已阻碍代码清洁。本方案给出**可分批执行**的删除计划。

---

## 2. 兼容层全景分类

| 类别 | 数量 | 位置 | 风险 | 删除建议 |
|---|---|---|---|---|
| **A. evaluation [SHIM] 重导出文件** | 30+ | `evaluation/*.py` + `evaluation/statistics/*.py` + `evaluation/unified/*.py` + `evaluation/cli/__init__.py` + `evaluation/market_assessment/*.py` + `evaluation/reporting/package_protocol.py` + `evaluation/_compat.py` | 低 | ✅ 可删除 |
| **B. ml.platform.strategy re-export shims** | 6 | `ml/platform/components/strategy/{jq_strategies,migrated_jq_strategies,legacy_strategies,production_strategies,strategy_registry,config,c7,comparison}.py` | 低 | ✅ 可删除 |
| **C. ml.platform.evaluators re-export shims** | 2 | `ml/platform/evaluators/{metrics_daily,stability}.py` | 低 | ✅ 可删除 |
| **D. ml.platform.protocols re-export** | 1 | `ml/platform/protocols/component.py` | 低 | ✅ 可删除 |
| **E. cli_commands 重导出** | 2 | `cli_commands/_console.py`, `cli_commands/_utils.py` | 低 | ✅ 可删除 |
| **F. timing_engine types 重导出** | 2 | `timing_engine/types.py`, `timing_engine/realtime_types.py` | 低 | ✅ 可删除 |
| **G. factors re-export** | 3 | `factors/preprocess.py`, `factors/core.py`, `factors/strategy_b.py` | 中 | ✅ 可删除 |
| **H. visualization legacy 加载器** | 1 | `visualization/charts/__init__.py` 中 `_legacy_path` 段 + `visualization/__init__.py` legacy plotly 段 | 中 | ⚠️ 需评估是否还有 matplotlib 旧函数仍被调用 |
| **I. strategies 兼容别名** | 3 | `strategies/fscore_quality.py` (整文件), `strategies/registry.py` 中 `StrategyMetadata` 别名, `_LEGACY_PATH` fallback | 中 | ✅ 可删除（但需补全 strategy_class 字段） |
| **J. factors/run_validation.py 旧路径写** | 1 | L42 `data_cache/temp/reports/validation/` | 中 | ✅ 可删除（同步 AGENTS.md 目录） |
| **K. 旧数据路径硬编码** | 6 | `core/theme_cache.py` `_OLD_CACHE_DIR` + `evaluation/statistics/audit/ledger.py` 等 | 中 | ⚠️ 需数据迁移后删除 |
| **L. 第三方库兼容 shim** | 1 | `data/_compat/py_mini_racer.py` + `data/__init__.py` 顶部 SafeMiniRacer | 高 | ⚠️ ARM macOS 环境下保留，等上游修复 |
| **M. importlib 动态加载旧脚本** | 4 | `api/industry_signal.py`, `cli_commands/backtest.py`, `cli_commands/market/sentiment.py` | 高 | ⚠️ 需要先修 DuckDB TProtocolException 根因 |
| **N. 旧哨兵兼容** | 1 | `core/store/manager.py` `__NULL__` 兼容 | 中 | ⚠️ 需数据迁移，旧 parquet 读不出 |
| **O. legacy 策略目录** | 1 整目录 | `strategies/legacy/` (Strat01..Strat19) | - | ❌ 保留（canonical 位置，非 shim） |
| **P. pyarrow/scipy/talib mock** | 1 | `factors/run_validation.py` L100-181 | - | ❌ 保留（测试用） |
| **Q. 顶层惰性映射** | 1 | `analysis_v2/__init__.py` `_ATTR_MAP` | - | ❌ 保留（公共 API 入口） |

---

## 3. 删除可行性判断

### 3.1 可以删除 ✅

- **A–G 类**：这些是纯粹的 re-export shim，新路径已存在。删除后：
  - 旧 import 仍可工作（因为 re-export），但会触发 `DeprecationWarning` → 未来版本可删
  - 实际上是“假兼容”，因为 Python 仍允许 `from X import Y` 即使 Y 来自子模块
  - 删除后若有人用旧路径会报 `AttributeError` → 这是期望的“清理信号”

### 3.2 部分场景需保留 ⚠️

| 文件 | 原因 | 保留建议 |
|---|---|---|
| `py_mini_racer.py` | ARM macOS Python 3.12+ dlsym issue，akshare 依赖 | 保留；等上游 fix，或全体切 x86 后再删 |
| `visualization/charts/__init__.py` 旧 matplotlib | `_mpl_backend.py` 仍提供 `plot_group_returns` 等函数 | 保留；除非能确认无调用，否则不删 |
| `evaluation/statistics/audit/ledger.py` `__NULL__` 兼容 | 旧 parquet 仍有 `__NULL__` 哨兵 | 保留；直到全库数据迁移完成 |
| `factors/run_validation.py` 模拟 mock | 仅测试 fixture | 保留 |

### 3.3 不删 ❌

| 类别 | 原因 |
|---|---|
| `strategies/legacy/` 目录 | ADR-0004 规定：这是策略的 canonical source，名字里带 legacy 只是说明它们是“历史迁移来的”，不是兼容层 |
| `analysis_v2/__init__._ATTR_MAP` | 公共 API 入口，设计即是惰性加载 |
| `analysis_v2/evaluation/_compat.py` | 这是 `evaluation.__getattr__` 的代理层，删除前需确认所有调用方已改用子包路径 |

---

## 4. 6 步式迁移计划

### PR 1 — 删 5 个 `.bak` 备份文件

**文件**：
```
analysis_v2/core/theme_cache.py.bak
analysis_v2/core/__init__.py.bak
analysis_v2/strategies/industry_rotation.py.bak
analysis_v2/ml/platform/components/strategy/production_strategies.py.bak
analysis_v2/ml/platform/components/strategy/strategy.py.bak
```

**动作**：`rm` 这 5 个文件

**验证**：
```bash
pytest -q && ruff check . && mypy analysis_v2/
```

**风险**：极低（备份文件不参与 import）

---

### PR 2 — evaluation [SHIM] 大扫除

**前置动作**：扫描并替换所有旧路径调用

```bash
# 扫描 old import
rg -l 'from analysis_v2\.evaluation\.(rolling_ic|cost_adjustment|quarterly_reeval|event_study|conditional_ic|panel_utils|unified|cli)'
rg -l 'from analysis_v2\.evaluation\.statistics\.(pbo|pit_audit|batch_audit|trace|ledger|eval_directory|orthogonality|neutralized_ic|factor_correlation|factor_returns|ic_stability|rolling_ic|conditional_ic|anti_overfit|overfitting|adversarial|decay_detection|fdr|thresholds|dsr|dimension_mapping|family_map|pool_selection|temporal_scoring|calibration_drift)'
```

**映射表**（见 `evaluation/_compat.py:_COMPAT`）：

| 旧路径 | 新路径 |
|---|---|
| `analysis_v2.evaluation.rolling_ic` | `analysis_v2.evaluation.statistics.ic.rolling_ic` |
| `analysis_v2.evaluation.cost_adjustment` | `analysis_v2.evaluation.statistics.cost_adjustment` |
| `analysis_v2.evaluation.quarterly_reeval` | `analysis_v2.evaluation.statistics.quarterly_reeval` |
| `analysis_v2.evaluation.event_study` | `analysis_v2.evaluation.statistics.event_study` |
| `analysis_v2.evaluation.conditional_ic` | `analysis_v2.evaluation.statistics.ic.conditional_ic` |
| `analysis_v2.evaluation.statistics.ic.rolling_ic` | 同上 |
| ... | ... |

**删除文件**：
- `evaluation/rolling_ic.py`
- `evaluation/cost_adjustment.py`
- `evaluation/quarterly_reeval.py`
- `evaluation/event_study.py`
- `evaluation/conditional_ic.py`
- `evaluation/unified/evaluator.py`
- `evaluation/unified/__init__.py`
- `evaluation/cli/__init__.py`
- `evaluation/market_assessment/__init__.py`
- `evaluation/market_assessment/_pipeline.py`
- `evaluation/market_assessment/_presets.py`
- `evaluation/reporting/package_protocol.py`
- `evaluation/statistics/ic/rolling_ic.py`
- `evaluation/statistics/ic/conditional_ic.py`
- `evaluation/statistics/ic/factor_correlation.py`
- `evaluation/statistics/ic/orthogonality.py`
- `evaluation/statistics/ic/neutralized_ic.py`
- `evaluation/statistics/scoring/family_map.py`
- `evaluation/statistics/scoring/pool_selection.py`
- `evaluation/statistics/scoring/temporal_scoring.py`
- `evaluation/statistics/robustness/pbo.py`
- `evaluation/statistics/robustness/anti_overfit.py`
- `evaluation/statistics/robustness/overfitting.py`
- `evaluation/statistics/robustness/decay_detection.py`
- `evaluation/statistics/audit/ledger.py`
- `evaluation/statistics/audit/trace.py`
- `evaluation/statistics/audit/batch_audit.py`
- `evaluation/statistics/audit/eval_directory.py`
- `evaluation/statistics/significance/fdr.py`
- `evaluation/statistics/significance/dsr.py`
- `evaluation/statistics/significance/thresholds.py`
- `evaluation/statistics/factor_returns.py`
- `evaluation/statistics/ic/factor_correlation.py` (re-export)
- `evaluation/_compat.py`
- `evaluation/__init__.py` 中的 `def __getattr__`

**同步修改**：`analysis_v2/__init__.py._ATTR_MAP` 中所有指向 `.evaluation` 的符号，改到对应子包路径。

**验证**：
```bash
pytest tests/evaluation/ -q
analysis-v2 eval run --factor qlib_alpha158_MA5
```

---

### PR 3 — ml.platform re-export shims

**删除文件**：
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

**导入路径映射**：

| 旧路径 | 新路径 |
|---|---|
| `ml.platform.components.strategy.jq_strategies` | `strategies.jq.original` |
| `ml.platform.components.strategy.migrated_jq_strategies` | `strategies.jq.migrated` |
| `ml.platform.components.strategy.legacy_strategies` | `strategies.legacy` |
| `ml.platform.components.strategy.production_strategies` | `strategies.production` |
| `ml.platform.components.strategy.strategy_registry` | `strategies.registry` |
| `ml.platform.components.strategy.config` | `strategies.config` |
| `ml.platform.components.strategy.c7` | `strategies.production.c7` |
| `ml.platform.components.strategy.comparison` | `strategies.comparison` |
| `ml.platform.evaluators.metrics_daily` | `evaluation.robustness.metrics_daily` |
| `ml.platform.evaluators.stability` | `evaluation.robustness.stability` |
| `ml.platform.protocols.component` | 具体路径需 grep 确认 |

**验证**：
```bash
pytest tests/strategies/ tests/ml/ -q
```

---

### PR 4 — cli_commands + timing_engine + factors re-export

**删除文件**：
```
cli_commands/_console.py
cli_commands/_utils.py
timing_engine/types.py
timing_engine/realtime_types.py
factors/preprocess.py (仅 re-export 部分)
factors/core.py
factors/strategy_b.py
```

**导入映射**：

| 旧路径 | 新路径 |
|---|---|
| `cli_commands._console.{console,err,error,info,out}` | `core.console` |
| `cli_commands._utils` | `cli_commands._shared` |
| `timing_engine.types.{BarEvent,TickEvent}` | `core.types` |
| `timing_engine.types.{DrawbackResult,SentimentGateResult}` | 各自子模块 |
| `factors.preprocess.standardize_panel,winsorize_panel` | `core.preprocess` |
| `factors.core` | `core` |
| `factors.strategy_b` | 具体函数需查调用方 |

**验证**：
```bash
pytest tests/ -q -m "not slow"
analysis-v2 --help
```

---

### PR 5 — strategies 兼容别名

**5.1 删除文件**：
```
strategies/fscore_quality.py
```

**调用方迁移**：
```bash
rg -l 'FScoreQualityStrategy|fscore_quality'
```
替换为：
```python
from analysis_v2.strategies.config import StrategyMeta, WeightComposeSpec
from analysis_v2.strategies.protocol import WeightedCompositeStrategy

meta = StrategyMeta(
    name="fscore_quality",
    directional_weights={"f_score": 1.0, "accrual": -1.0, "grossprofit": 1.0, "debt_to_equity_ratio": -1.0, "current_ratio": 1.0},
    standardize="zscore",
    top_k=30,
    rebalance_days=5,
    min_factors_required=2,
    weight_compose=WeightComposeSpec(op="equal"),
)
strategy = WeightedCompositeStrategy(meta=meta)
```

**5.2 删别名**：`strategies/registry.py:664`
```python
StrategyMetadata = StrategyMeta  # 删除此行
```
调用方改为 `StrategyMeta`。

**5.3 删 fallback**：`strategies/registry.py:553-587`

该段 `_LEGACY_PATH` + `_ensure_legacy_file_cache` + `_resolve_class_via_meta` 是为 `ALL_STRATEGIES` 中 `strategy_class` 字符串指向 `strategies.legacy.strat_XX_...` 而设置的兜底。

**替换方案**：在 `strategies/legacy/__init__.py` 中补全 19 条 StrategyMeta 的 `strategy_class` 字段：

```python
LEGACY_STRATEGIES = {
    name: StrategyMeta(
        name=name,
        strategy_class=f"analysis_v2.strategies.legacy.{module_name}",
        **other_fields,
    )
    for name, (module_name, other_fields) in legacy_meta_map.items()
}
```

**验证**：
```bash
analysis-v2 strategy picks --json | jq '.[] | select(.group=="legacy") | .name' | wc -l
# 应输出 19
```

---

### PR 6 — 旧数据路径清理

**6.1 `core/theme_cache.py`**：删 `_OLD_CACHE_DIR` + 7 处 fallback 遍历

**数据迁移脚本**（`scripts/migrate/migrate_theme_cache.py`）：
```python
import shutil
from pathlib import Path
from analysis_v2.core.config import TEMP_DIR, CACHE_DIR

old_dir = TEMP_DIR / "theme"
new_dir = CACHE_DIR / "theme"

if old_dir.exists():
    shutil.move(str(old_dir), str(new_dir))
    print(f"已迁移 {old_dir} -> {new_dir}")
```

**6.2 `factors/run_validation.py:42`**：`data_cache/temp/reports/validation/` → `data_cache/cache/validation/`

**同步**：AGENTS.md 目录表

**6.3 `evaluation/statistics/audit/ledger.py`**：`data_cache/evaluation/ledger.jsonl` → `data_cache/cache/audit/ledger.jsonl`

**6.4 `evaluation/reporting/market_assessment/__init__.py`**：`data_cache/evaluation/market_analysis/` → `data_cache/cache/market_analysis/`

**6.5 `evaluation/statistics/ic/factor_correlation.py:26`**：`analysis_v2.evaluation.statistics.ic.factor_correlation` → `analysis_v2.core.factor_correlation`

**验证**：
```bash
analysis-v2 data meta
analysis-v2 eval run --factor qlib_alpha158_MA5
```

---

## 5. 保留的兼容（不删）

| 文件 | 原因 |
|---|---|
| `data/_compat/py_mini_racer.py` | ARM macOS dlsym issue，等上游 fix |
| `visualization/charts/__init__.py` 旧 matplotlib | 仍被 `plot_group_returns` 等旧函数使用 |
| `evaluation/statistics/audit/ledger.py` `__NULL__` | 旧 parquet 哨兵兼容 |
| `strategies/legacy/` | canonical source，不是 shim |
| `factors/run_validation.py` mock | 测试用 |
| `analysis_v2/__init__._ATTR_MAP` | 公共 API 入口 |

---

## 6. 验证总流程

每个 PR 合并后跑：
```bash
ruff check . && ruff format .
mypy analysis_v2/
pytest -q -m "not slow"
analysis-v2 doctor analysis_v2/
analysis-v2 eval run --factor qlib_alpha158_MA5
analysis-v2 strategy picks --json | jq length
analysis-v2 data meta
```

---

## 7. 风险与回滚

| PR | 风险 | 回滚方法 |
|---|---|---|
| 1 | 极低 | 任意 commit revert |
| 2 | 低 | revert + 还原旧文件 |
| 3 | 低 | 同上 |
| 4 | 中 | 同上 |
| 5 | 中 | 恢复 `_LEGACY_PATH` fallback |
| 6 | 高 | 数据迁移不可逆，需从备份恢复 |

---

## 8. 附录：调用方扫描命令

```bash
# 扫描所有旧 evaluation 导入
rg -l 'from analysis_v2\.evaluation\.' analysis_v2 tests/

# 扫描所有旧 ml.platform 导入  
rg -l 'from analysis_v2\.ml\.platform\.' analysis_v2 tests/

# 扫描所有旧 factors 导入
rg -l 'from analysis_v2\.factors\.(core|preprocess|strategy_b)' analysis_v2 tests/

# 扫描所有旧 cli_commands/_console 或 _utils 导入
rg -l 'from analysis_v2\.cli_commands\._(console|utils)' analysis_v2 tests/

# 扫描所有旧 timing_engine/types 导入
rg -l 'from analysis_v2\.timing_engine\.types' analysis_v2 tests/
```

---

*文档生成于 2026-04-28，基于 AGENTS.md 及项目源码扫描。