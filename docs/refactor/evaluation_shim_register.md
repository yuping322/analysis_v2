# Evaluation 垫片退役登记表

> 盘点命令：`rg -l '^"""\[SHIM\]' analysis_v2/evaluation/`
> 所有垫片都在访问时触发 `DeprecationWarning`，指向规范路径。
> 每季度按 `DeprecationWarning` 实际触发情况（测试日志 / scripts 运行日志）清理一轮；
> 删除垫片时同步从本表删行，并同步收紧
> `tests/evaluation/test_architecture_rules.py::ALLOWED_ROOT_MODULES`。

## 入口收口（阶段 1，2026-07-13）

| 垫片路径 | 转发目标 | 备注 |
|---|---|---|
| `evaluation/unified/__init__.py` | `statistics.facade.FactorEval` | |
| `evaluation/unified/evaluator.py` | `statistics.facade.FactorEval` | |
| `evaluation/cli/__init__.py` | `evaluation.pipeline` | 深路径（`cli.discovery` 等）未留垫片，调用方已直接改到 `pipeline.*` |
| `statistics/quality_gate.py` | 类内别名 `QualityGate = QualityAnalyzer`（同文件，非独立垫片） | |
| `evaluation/_compat.py` | 分发器本身，非转发单个模块 | 承接 70+ 历史导出符号，见文件内 `_COMPAT` 表 |

## statistics/ 内部分组（阶段 2，2026-07-13）

| 垫片路径 | 转发目标 |
|---|---|
| `statistics/neutralized_ic.py` | `statistics.ic.neutralized_ic` |
| `statistics/ic_stability.py` | `statistics.ic.ic_stability` |
| `statistics/factor_correlation.py` | `statistics.ic.factor_correlation` |
| `statistics/orthogonality.py` | `statistics.ic.orthogonality` |
| `statistics/factor_returns.py` | `statistics.ic.factor_returns` |
| `statistics/conditional_ic.py` | `statistics.ic.conditional_ic` |
| `statistics/rolling_ic.py` | `statistics.ic.rolling_ic` |
| `evaluation/conditional_ic.py` | `statistics.ic.conditional_ic` |
| `evaluation/rolling_ic.py` | `statistics.ic.rolling_ic` |
| `statistics/fdr.py` | `statistics.significance.fdr` |
| `statistics/dsr.py` | `statistics.significance.dsr` |
| `statistics/thresholds.py` | `statistics.significance.thresholds` |
| `statistics/overfitting.py` | `statistics.robustness.overfitting` |
| `statistics/anti_overfit.py` | `statistics.robustness.anti_overfit` |
| `statistics/adversarial.py` | `statistics.robustness.adversarial` |
| `statistics/pbo.py` | `statistics.robustness.pbo` |
| `statistics/decay_detection.py` | `statistics.robustness.decay_detection` |
| `statistics/batch_audit.py` | `statistics.audit.batch_audit` |
| `statistics/pit_audit.py` | `statistics.audit.pit_audit` |
| `statistics/trace.py` | `statistics.audit.trace` |
| `statistics/ledger.py` | `statistics.audit.ledger` |
| `statistics/eval_directory.py` | `statistics.audit.eval_directory` |
| `statistics/temporal_scoring.py` | `statistics.scoring.temporal_scoring` |
| `statistics/pool_selection.py` | `statistics.scoring.pool_selection` |
| `statistics/dimension_mapping.py` | `statistics.scoring.dimension_mapping` |
| `statistics/family_map.py` | `statistics.scoring.family_map` |
| `statistics/calibration_drift.py` | `statistics.calibration.drift` |

无需垫片（包目录直接占用旧模块名，见下方「说明」）：
`statistics.audit`（原 `audit.py`）、`statistics.scoring`（原 `scoring.py`）、
`statistics.calibration`（原 `calibration.py` → `calibration/core.py`，
`calibration/__init__.py` 重新导出）。

## 根目录散件归位（阶段 3，2026-07-13）

| 垫片路径 | 转发目标 |
|---|---|
| `evaluation/event_study.py` | `statistics.event_study` |
| `evaluation/cost_adjustment.py` | `statistics.cost_adjustment` |
| `evaluation/quarterly_reeval.py` | `statistics.quarterly_reeval` |
| `evaluation/market_assessment/__init__.py` | `evaluation.pipeline.market_assessment` |
| `evaluation/market_assessment/_pipeline.py` | `evaluation.pipeline.market_assessment._pipeline` |
| `evaluation/market_assessment/_presets.py` | `evaluation.pipeline.market_assessment._presets` |

## 证书与协议对齐（阶段 5，2026-07-13）

| 垫片路径 | 转发目标 |
|---|---|
| `evaluation/reporting/package_protocol.py` | `evaluation.protocol.package` |

## 历史遗留（早于本轮整治，优先清理）

| 垫片路径 | 转发目标 | 备注 |
|---|---|---|
| `evaluation/panel_utils.py` | `core.panel` | 2026-07-03 引入，已超一年未清理，是本表要打破的先例 |

## 说明：为什么有些"迁移"不需要垫片

当子包目录名恰好等于被迁入文件的原模块名时（如 `statistics/audit.py` →
`statistics/audit/audit.py`，子包目录叫 `audit`），Python 的 `PathFinder`
对常规包（带 `__init__.py` 的目录）的查找优先于同名 `.py` 模块 ——
`evaluation.statistics.audit` 这个导入路径本身没有变化，只是现在解析到包
而不是单文件。这种情况下如果同时保留一个 `statistics/audit.py` 垫片文件，
它会成为无法被导入到的死代码（包永远优先），所以本轮迁移中遇到这种情况
一律直接删除该死文件，不登记进本表。

## 退役检查清单（下次清理时）

1. 跑 `rg -l '^"""\[SHIM\]' analysis_v2/evaluation/` 核对本表与实际文件一致。
2. 对每个垫片，`grep -rn "<旧路径>"` 确认调用方是否已经清零（scripts/ 与
   tests/ 也要查，二者不受 CI 强制约束，最容易漏掉）。
3. 调用方清零的垫片直接删除文件；仍有调用方的，先把调用方改到新路径，
   下一轮再删垫片。
4. 删除垫片后同步收紧
   `tests/evaluation/test_architecture_rules.py::ALLOWED_ROOT_MODULES`
   （对根目录垫片）。
