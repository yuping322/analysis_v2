# evaluation 死代码清理方案

> 文档目的：基于 `analysis_v2/evaluation/` 全量调用关系扫描的结果，定位并清理死代码（无任何调用者的模块），同时对内部的"仅本包使用 helper"和"历史 shim"做规范化处理。

---

## 执行状态

**尚未执行**（仅分析文档，未做任何代码改动）。复现命令见 §7。

---

## 0. 背景与目标

`analysis_v2/evaluation/` 共 **166 个** Python 模块（不含 `__init__.py`），约 **42,610 行**。其中：

- 102 个模块（61%）被 evaluation 包外的代码 import（**LIVE**）
- 58 个模块（35%）仅在 evaluation 包内部被引用（**internal-only** helper，不是死代码）
- 6 个模块（4%）在仓库内**零导入**，确认为死代码
- 25 个文件是历史 shim（带 `[SHIM]` 注释 + `DeprecationWarning`），技术上无人 import 但按设计意图保留作为兼容窗口

死代码合计 **1,171 行**，占 evaluation 总量的 2.7%。清理目标：

1. 删除 6 个真正死代码（合计 1,171 行）
2. 复查 `scripts/`、`tests/` 调用边界，确认其中 2 个是"仅脚本/仅测试用"，与对应调用方一起处理
3. 顺手消除 `candidates_to_unified` 的两份重复实现

---

## 1. 方法论

判定规则（每个 evaluation 模块 M 的"是否有调用者"）：

1. 取 M 的完整 dotted path（例如 `analysis_v2.evaluation.statistics.facade`）
2. 取 M 的所有顶层公开符号（`def`/`class` 名称 + 顶层 `ALL_CAPS` 变量）
3. 把这两个集合作为 ripgrep pattern，在以下范围内扫**真实 import 语句**（`from X import Y` 或 `import X`）：
   - `analysis_v2/` 下所有 Python 文件（**排除 `evaluation/` 自身**）
   - `tests/` 下所有 Python 文件
4. 不计入"调用者"的范围（按 AGENTS.md 规约）：
   - `scripts/` —— ad-hoc 维护脚本，按规约会被清理
   - `examples/`、`tools/`、`docs/`、`research_old_backup/`、`data_cache/`、`logs/`、`.uv-cache*`、`.venv*`
5. 模块自身（`grep -v "^$f$"`）也不计
6. shim 文件（无 `def`/`class` 的纯 re-export）单独标注，不归入死代码

复现命令：`bash /tmp/eval_analysis/analyze11.sh`（约 5 秒，输出到 `/tmp/eval_analysis/results_v11.txt`）。

---

## 2. 调用关系全景

### 2.1 evaluation 被谁用（外部 LIVE 调用者）

| 调用方 | import 行数 | 文件数 | 典型符号 |
|--------|------------|--------|----------|
| `analysis_v2/api/__init__.py` | 17 | 1 | `FactorEval`, `quick_eval`, `evaluate_factors`, `group_returns`, `walkforward` |
| `analysis_v2/cli_commands/` | 87 | 20 | `UnifiedEvaluator`, `OOSCertificate`, gates 全家 |
| `analysis_v2/factors/champions/ingest.py` | 7 | 1 | `OOSCertificate`, gates |
| `analysis_v2/ml/platform/{evaluators,components}/` | 5 | 3 | `evaluation.robustness.*` |
| `analysis_v2/strategies/risk/` | 3 | 3 | `strategy_certificate`, `oos_deploy_gate`, `decay_monitor` |
| `analysis_v2/strategies/regime/`, `analysis_v2/signals/quant_lab/` | 3 | 3 | `Regime`, gates |
| `analysis_v2/backtesting/` | 3 | 3 | `walk_forward_eval`, gates |
| `analysis_v2/visualization/easy_plot.py` | 1 | 1 | IC 时序图 |
| `analysis_v2/core/factor_cache.py` | 1 | 1 | `factor_correlation` |
| `tests/` | 大量 | 多个 | 全套 |

### 2.2 evaluation 内部 5 步流水线

```
data panel → statistics(算) → gates(判) → reporting(报) → pipeline(串)
             Layer 1         Layer 2      Layer 1→2     Layer 2
```

**单向依赖**（来自 `evaluation/__init__.py` 注释）：
- `statistics ⊥ backtesting`
- `reporting ⊥ backtesting`（唯一允许依赖 backtesting 的层）
- `pipeline ⊥ reporting`
- `gates` 通过 `__init__.py` 自动注册到 `GateRegistry`，调用方通过 `UnifiedEvaluator` 间接使用

### 2.3 evaluation 内部子包调用热度

LIVE 模块（被外部 import）按子包分布：

| 子包 | LIVE 数 | 含义 |
|------|---------|------|
| `evaluation/statistics` (顶层) | 25 | `FactorEval`、`fast_batch_evaluator`、`FactorRegistry` 等门面 |
| `evaluation/gates` | 16 | 15 个 Gate wrapper + 1 个 base |
| `evaluation/reporting/market_assessment/` | 10 | dim/四维/八维评估体系 |
| `evaluation/statistics/data_quality/` | 9 | 数据质量校验 |
| `evaluation/` 顶层 | 9 | `unified_types`, `_compat`, `unified_types` 等 |
| `evaluation/reporting` | 6 | OOS 证书、八维度合成等 |
| `evaluation/pipeline` | 5 | 评估流程编排 |
| `evaluation/statistics/composite` | 4 | 复合因子评估 |
| 其他子包 | 18 | IC/regime/significance/scoring 等 |

---

## 3. 死代码清单（6 个模块，1,171 行）

按"清理优先级"排序。

### 3.1 `_constants.py`（39 行）—— 注释与现实脱节

**路径**：`analysis_v2/evaluation/_constants.py`

**导出**：`META_COLUMNS`（dict，29 个字段映射）、`CSV_NON_FACTOR_COLUMNS`（frozenset）

**问题**：模块顶部 docstring 写 "Other modules import from here instead of maintaining duplicate copies"，但仓库内**零调用方**。`data_quality_constants` 是另一处独立维护的常量，与本文件完全无关（见 `core/factor_cache.py` 注释）。

**验证命令**：
```bash
rg "_constants|META_COLUMNS|CSV_NON_FACTOR_COLUMNS" analysis_v2/ tests/ --type py
# 期望输出：本文件自身 + 无任何 import
```

**清理建议**：
1. 在删除前，先确认是否真的需要这份"single source of truth"——若需要，从 29 个字段中挑出确实在用的（META_COLUMNS 应当匹配 `core.data_quality_constants` 的字段集），并写一个迁移 PR 把这两个常量合并
2. 若不需要，直接删除文件
3. 同时把 `core/data_quality_constants.py` 加一行注释，明确"evaluation 不再有自己的副本，统一从这里来"

**风险等级**：🟢 低

---

### 3.2 `reporting/evaluation_backtest_bridge.py`（244 行）—— 零调用

**路径**：`analysis_v2/evaluation/reporting/evaluation_backtest_bridge.py`

**导出**：`ICvsBacktestComparison`、`batch_compare`、`compare_ic_vs_backtest`、`compute_alpha_realization`、`compute_predicted_return_from_ic`

**问题**：模块 docstring 写"IC 预测收益 vs 回测实际收益对比分析"，定位很清晰（这正是 production 缺失能力），但仓库内**零调用方**。该能力应该在 `evaluation.reporting` 或 `backtesting` 层实现，目前属于"应该有人写、但没人调用"的状态。

**验证命令**：
```bash
rg "evaluation_backtest_bridge|batch_compare|ICvsBacktestComparison|compute_alpha_realization|compute_predicted_return_from_ic" analysis_v2/ tests/ --type py
# 期望输出：本文件自身 + 无任何 import
```

**清理建议（二选一）**：
- **选项 A（推荐）**：保留并接入到生产链
  1. 在 `evaluation/pipeline/cmd_evaluate.py` 或 `reporting/oos_certificate.py` 中找到合适挂载点（OOS 证书生成时同时输出 IC 兑现率）
  2. 把 `compare_ic_vs_backtest()` 加到 `UnifiedEvaluator.evaluate_factor()` 的报告段落
  3. 在 `cli_commands/evaluation.py` 加一个 `--emit-ic-vs-bt` flag
- **选项 B**：直接删除文件，理由归档到 commit message（"功能未接通生产，保留会增加维护负担；后续若需要可从 git history 恢复"）

**风险等级**：🟡 中（功能有价值，但当前未在用）

---

### 3.3 `reporting/factor_pool_routing.py`（92 行）—— 与 `fast_batch_evaluator` 重复

**路径**：`analysis_v2/evaluation/reporting/factor_pool_routing.py`

**导出**：`candidates_to_unified`、`route_and_save`

**问题**：`candidates_to_unified` 在 `statistics/fast_batch_evaluator.py` 中**有第二份实现并被生产代码调用**。本文件是孤儿实现。

**验证命令**：
```bash
rg "factor_pool_routing" analysis_v2/ tests/ --type py
# 期望输出：本文件自身 + logger name 匹配（不算 import）
```

**清理建议**：
1. 直接删除 `reporting/factor_pool_routing.py`
2. **顺手统一实现**：`statistics/fast_batch_evaluator.py` 里的 `candidates_to_unified` 是真用的，但它是 Layer 1（statistics），按 AGENTS.md 单向依赖规则，statistics 不应依赖 reporting。这里需要把 `candidates_to_unified` 重构到更合适的位置（建议：放进 `pipeline/factor_routing.py` 作为新文件，或把实现移到 `reporting/unified.py` 让 statistics 改走轻量包装）
3. 跑 `pytest tests/ -k "factor_pool or fast_batch or candidates"` 确认无回归

**风险等级**：🟢 低（孤儿实现，无外部调用）

---

### 3.4 `reporting/market_assessment/dim_report.py`（265 行）—— 报告生成器零调用

**路径**：`analysis_v2/evaluation/reporting/market_assessment/dim_report.py`

**导出**：`report_daily_view`、`report_one_shot`

**问题**：模块 docstring 写"统一报表层"，但同包内已有 `dim_metrics.py`、`dim_significance.py`、`dim_framework.py` 等多个 LIVE 模块在跑实际计算。`dim_report.py` 想做"把上述三个串起来加上标准化输出格式"，但**没有被任何调用方串起来**。

**验证命令**：
```bash
rg "from.*dim_report|from analysis_v2\.evaluation\.reporting\.market_assessment\.dim_report|dim_report\.report" analysis_v2/ tests/ --type py
# 期望输出：本文件自身 + 无任何 import
```

**清理建议**：
1. 检查 `reporting/market_assessment/four_dim_report.py`（20 个外部 import，LIVE）是否本就该调用 `dim_report.py` —— 若设计上是 FOUR_DIM 调 dim_report 拼装，那就把 `dim_report.py` 接进 `four_dim_report.py`
2. 若不需要拼装，直接删除

**风险等级**：🟡 中（与已有 LIVE 模块可能存在未实现的设计契约）

---

### 3.5 `reporting/strategy_comparator.py`（234 行）—— 仅脚本用

**路径**：`analysis_v2/evaluation/reporting/strategy_comparator.py`

**导出**：`ComparisonResult`、`StrategyResult`、`compare_results`、`run_comparison_report`

**唯一调用方**：`scripts/strategy/compare_ml.py`

```bash
from analysis_v2.evaluation.reporting.strategy_comparator import compare_results
```

**问题**：按 AGENTS.md，"**scripts/** 目录定位：长期维护的脚本" —— 但紧接的"**临时调试脚本**：完成后删除"和"**一次性数据处理**：完成后评估是否保留"都暗示 scripts/ 里的东西生命周期短。`compare_ml.py` 不在 CLI 命令树里，是 ad-hoc 对比脚本。

**清理建议**：
1. 把 `compare_results()` 的能力并入 `cli_commands/strategy.py`（如果还没有的话），作为 `analysis-v2 strategy compare A B` 子命令
2. 把 `scripts/strategy/compare_ml.py` 改用新 CLI 命令
3. 删 `reporting/strategy_comparator.py` 和 `scripts/strategy/compare_ml.py`

**风险等级**：🟢 低（功能可由 CLI 替代）

---

### 3.6 `statistics/regime_conditional.py`（297 行）—— 仅测试用

**路径**：`analysis_v2/evaluation/statistics/regime_conditional.py`

**导出**：`RealizationChainResult`、`RegimeConditionalICResult`、`RegimeTimingTestResult`、`test_regime_conditional_ic`、`test_realization_chain`、`test_regime_timing_significance`

**唯一调用方**：`tests/test_new_infra/test_regime_conditional.py`

```python
from analysis_v2.evaluation.statistics import regime_conditional as rc_mod
result = rc_mod.test_regime_conditional_ic(...)
assert isinstance(result, rc_mod.RegimeConditionalICResult)
```

**问题**：这是典型的"模块+测试成对出现却无人用"。`regime/classifier.py`（LIVE）有 Regime 分类能力，`significance/` 下有 ANOVA/Mann-Whitney 实现——本模块想做的"按 regime 切片 IC + 兑现链 + 时序显著性"在生产链上没有任何调用点。

**清理建议**：
1. 把 `test_realization_chain` / `test_regime_timing_significance` 的能力并入 `statistics/significance/`（已有 ANOVA 基建）或 `statistics/regime/`（已有 classifier）
2. 删 `regime_conditional.py` 和对应测试
3. 跑 `pytest tests/test_new_infra/test_regime_conditional.py` 确认（应 FAIL），再删文件

**风险等级**：🟢 低（功能可整合到现有 regime/significance 子包）

---

## 4. Internal-only 模块（58 个）—— 不是死代码，不删

按子包分布：

| 子包 | 数量 | 用途 |
|------|------|------|
| `statistics/data_quality/` | 10 | `comparator`、`consistency`、`coverage`、`scoring_rules`、`scoring_utils`、`trust`、`verify`、`symbols`、`source_registry`、`sources` —— 由 LIVE 的 `validation.py` 编排 |
| `statistics/audit/` | 6 | `audit`、`batch_audit`、`eval_directory`、`ledger`、`lookahead_audit`、`pit_audit` —— 由 LIVE 的 `unified_types` + `reporting/unified.py` 引用 |
| `statistics/robustness/` | 5 | `adversarial`、`anti_overfit`、`decay_detection`、`overfitting`、`pbo` —— 由 LIVE 的 `gates/{dsr,pbo,adversarial,anti_overfit}_gate.py` 包装 |
| `statistics/scoring/` | 4 | `dimension_mapping`、`family_map`、`pool_selection`、`temporal_scoring` —— scoring 主题包内部 helper |
| `statistics/ic/` | 4 | `ic_stability`、`neutralized_ic`、`orthogonality`、`rolling_ic` —— IC 主题包内部 helper |
| `statistics/factor_quality/` | 4 | `basic`、`cleaning`、`compare`、`comprehensive` —— 因子质量校验 |
| `evaluation/robustness/` | 4 | `bootstrap`、`capacity`、`redundancy`、`walk_forward` —— 由 `statistics` 转发，外部通过 `ml.platform.evaluators` 间接用 |
| `reporting/strategy_lifecycle/` | 3 | `config`、`funnel`、`tracker` —— 由 LIVE 的 `funnel_report_generator.py` 编排 |
| `statistics/significance/` | 2 | `dsr`、`thresholds` —— 显著性主题包内部 |
| 其他顶层 | 14 | `_utils`、`pipeline/reporter`、`reporting/report_builder` 等 |

**为什么不是死代码**：这些是 LIVE 模块的 pluming helper。删除会导致 LIVE 模块编译失败。例如：
- `pipeline/reporter.py::ReportGenerator` → 被 `cmd_evaluate.py` import
- `audit/ledger.py::Ledger` → 被 `reporting/unified.py` import 用于 DSR 多重检验 N

**处理建议**：保持现状，不需要清理。

---

## 5. Shim 文件（25 个）—— 计划内保留，不删

完整清单：

```
_constants.py, panel_utils.py
statistics/{adversarial, anti_overfit, batch_audit, calibration_drift,
            conditional_ic, decay_detection, dimension_mapping, dsr,
            eval_directory, family_map, fdr, ic_stability, neutralized_ic,
            orthogonality, overfitting, pbo, pit_audit, pool_selection,
            rolling_ic, temporal_scoring, thresholds, trace}.py
statistics/data_quality/scoring_utils.py
```

每个文件都是 `from analysis_v2.evaluation.statistics.<新路径> import *` 格式，顶部发 `DeprecationWarning`。这些是 `_compat.py` 之外的**显式标注的旧路径兼容窗口**。

**处理建议**：
1. 暂不动（按设计意图保留）
2. 下一个清理周期前，先统计"哪些 shim 触发过 `DeprecationWarning`"（生产日志）——只有真有调用方走旧路径的才需要保留 1 个版本
3. 当前评估：所有 25 个 shim 都"无人 import"，技术上可以全删；但因为是 `_compat.py` 的姐妹机制，删除节奏应与 `_compat.py` 同步（参考 `docs/plans/compatibility_cleanup_plan.md` PR7）

---

## 6. 执行计划（PR 拆分）

按风险等级从小到大、依赖关系从弱到强排列。

### PR1：清理真正死代码（4 文件，约 640 行）

**范围**：
- `analysis_v2/evaluation/_constants.py` —— 删除
- `analysis_v2/evaluation/reporting/factor_pool_routing.py` —— 删除
- `analysis_v2/evaluation/reporting/market_assessment/dim_report.py` —— 删除
- 顺手消除 `statistics/fast_batch_evaluator.py::candidates_to_unified` 的依赖——把它移到合适位置或简化

**验证步骤**：
```bash
# 1. 搜索 4 个目标模块的字符串引用（应为空）
rg "evaluation._constants|evaluation.reporting.factor_pool_routing|evaluation.reporting.market_assessment.dim_report" \
   analysis_v2/ tests/ --type py

# 2. 跑全量测试
pytest tests/ -q

# 3. 跑 ruff
ruff check . && ruff format .

# 4. 跑 mypy（仅 evaluation 包）
mypy analysis_v2/evaluation/
```

**回滚方案**：`git revert <commit>` 即可，4 个文件无副作用。

---

### PR2：评估 `evaluation_backtest_bridge.py` 的去留

**前置**：与用户确认方向（§3.2 选项 A 或 B）

**若选项 B（直接删除）**：
```bash
# 1. 搜索引用（应为空）
rg "evaluation_backtest_bridge|ICvsBacktestComparison|compute_alpha_realization|compute_predicted_return_from_ic" \
   analysis_v2/ tests/ --type py

# 2. 删除 + 跑测试
rm analysis_v2/evaluation/reporting/evaluation_backtest_bridge.py
pytest tests/ -q
```

**若选项 A（接入生产）**：需要先设计 `UnifiedEvaluator` 的接入点，预计 200~400 行新增代码，独立 PR。

---

### PR3：`strategy_comparator.py` + `scripts/strategy/compare_ml.py` 联动处理

**步骤**：
1. 把 `compare_results()` 能力并入 `cli_commands/strategy.py`（添加 `analysis-v2 strategy compare A B` 子命令）
2. 修改 `scripts/strategy/compare_ml.py` 调用新 CLI 命令
3. 删除 `analysis_v2/evaluation/reporting/strategy_comparator.py`
4. 删除 `scripts/strategy/compare_ml.py`

**验证**：
```bash
rg "strategy_comparator|ComparisonResult|StrategyResult" analysis_v2/ tests/ scripts/ --type py
# 期望输出：本文件自身 + 新 CLI 实现 + 无 compare_ml.py
pytest tests/ -q
```

---

### PR4：`regime_conditional.py` 整合到 `significance/` / `regime/`

**步骤**：
1. 把 `test_realization_chain` / `test_regime_timing_significance` 的核心算法（ANOVA、Mann-Whitney、兑现链 lag 相关）迁入 `statistics/significance/thresholds.py` 或 `statistics/regime/classifier.py`
2. 更新 `tests/test_new_infra/test_regime_conditional.py` 测试以调用新位置
3. 删除 `analysis_v2/evaluation/statistics/regime_conditional.py`

**验证**：
```bash
pytest tests/test_new_infra/test_regime_conditional.py -v
# 应仍通过（指向新实现）
pytest tests/ -q
```

---

### PR5：复查 shim（可选，长期）

不在本次清理范围。下一个清理周期（建议 2026 Q3）前先采集 `DeprecationWarning` 触发频次。

---

## 7. 复现与验证

### 7.1 重新跑分析

```bash
# 全量分析（~5 秒）
bash /tmp/eval_analysis/analyze11.sh

# 输出位置
cat /tmp/eval_analysis/results_v11.txt

# 关键统计
grep "^Live\|^Internal-only\|^DEAD" /tmp/eval_analysis/results_v11.txt
```

### 7.2 验证死代码清单

```bash
# 6 个目标模块的逐个验证
for m in \
  "analysis_v2.evaluation._constants" \
  "evaluation.reporting.evaluation_backtest_bridge" \
  "evaluation.reporting.factor_pool_routing" \
  "evaluation.reporting.market_assessment.dim_report" \
  "evaluation.reporting.strategy_comparator" \
  "evaluation.statistics.regime_conditional"; do
  echo "=== $m ==="
  rg "$m" analysis_v2/ tests/ --type py | grep -v "${m//./\/}.py:" | head -3
done
```

### 7.3 验证删除后无回归

```bash
# 删除每个候选前
pytest tests/ -q --tb=no | tail -1

# 删除后
pytest tests/ -q --tb=no | tail -1

# 期望：PASS 数量相同或更多
```

---

## 8. 风险登记

| 风险 | 影响 | 缓解 |
|------|------|------|
| 误判 `_constants.py` 为死代码，但下游某次 cherry-pick 会重新引入 | 低 | PR1 删除前在 commit message 标注字段含义；建议合并 `core/data_quality_constants.py` |
| `evaluation_backtest_bridge` 是"未来功能"，删了之后要做要重写 | 中 | PR2 让用户决策；选 B 时归档设计文档 |
| `dim_report.py` 与 `four_dim_report.py` 存在未实现的设计契约 | 中 | PR1 删除前先确认 `four_dim_report.py` 完整自包含 |
| `candidates_to_unified` 重复实现被生产链路依赖 | 中 | PR1 同步重构 `fast_batch_evaluator.py` 的实现位置 |
| 删 shim 时漏掉某个间接调用方（通过 `_compat`） | 中 | 删除前先 grep `_compat.py` 查找所有转发映射；逐条确认新路径有等价符号 |
| `regime_conditional` 与 `significance/` / `regime/` 整合时漏掉边界条件 | 低 | PR4 先把算法逐函数迁，测试跟着迁，最后删原文件 |

---

## 附录 A：完整 LIVE 模块清单（102 个）

按子包分组（按调用热度降序）：

**evaluation/statistics/**（25 个）
- `facade.py` (FactorEval) / `unified_types.py` / `registry.py` (FactorRegistry)
- `fast_batch_evaluator.py` / `ic/conditional_ic.py` / `ic/ic_stability.py` (shim) / `ic/neutralized_ic.py`
- `data_quality/sources.py` / `data_quality/scoring_core.py` / `data_quality/comparator.py` / ...
- `significance/fdr.py` (FDRController) / `significance/thresholds.py` / `significance/dsr.py`
- `cap_stratification.py` / `event_study.py` / `ledger.py` (Ledger)
- `composite/builder.py` / `composite/clustering.py` / `composite/evaluation.py`
- `pool_selection.py` (shim) / `dim_significance` ... (略)

**evaluation/gates/**（16 个）：全部 15 个 Gate wrapper + base

**evaluation/reporting/**（6 个）
- `oos_certificate.py` (OOSCertificate) / `unified.py` (UnifiedEvaluator)
- `eight_dimensions.py` / `factor_report.py` / `market_assessment/dim_metrics.py` ...
- `monitor_industry_reversal.py` / `monitor_prp_sign.py`

**evaluation/pipeline/**（5 个）
- `__init__.py` 公开 `EvaluationEngine` / `cmd_evaluate.py` / `loader.py` (DataLoader)
- `market_assessment/_pipeline.py` (run_assessment)

完整 102 个 LIVE 模块详见 `/tmp/eval_analysis/results_v11.txt` 的 `=== LIVE ===` 段。

---

## 附录 B：完整 Internal-only 模块清单（58 个）

见 `/tmp/eval_analysis/results_v11.txt` 的 `=== INTERNAL-ONLY ===` 段，按子包分组：
- statistics/audit/ (6)
- statistics/data_quality/ (10)
- statistics/factor_quality/ (4)
- statistics/ic/ (4)
- statistics/robustness/ (5)
- statistics/scoring/ (4)
- statistics/significance/ (2)
- statistics/calibration/ (1)
- statistics/ (12 顶层)
- evaluation/robustness/ (4)
- reporting/strategy_lifecycle/ (3)
- reporting/ (1)
- pipeline/ (1)
- evaluation/ (1)

---

## 附录 C：与现有清理计划的关系

- `docs/plans/compatibility_cleanup_plan.md` PR7：`_compat.py` 130 个懒加载符号
- `docs/plans/data_factor_lifecycle_plan_20260728.md`：并发红线、机械看守
- 本文档：聚焦 evaluation 包内部的死代码与重复实现

三者执行顺序建议：本 PR1~PR4 → compatibility PR7 → 下一个清理周期统一复查 shim。
