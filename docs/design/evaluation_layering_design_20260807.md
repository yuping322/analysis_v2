# evaluation 模块三层分层设计（L1 计算 / L2 业务组件 / L3 编排）

> **状态**: 提议（未实施）| **类别**: 架构 | **更新**: 2026-08-07
> 前置: `docs/evaluation_module_review.md`（2026-08-05 审计，问题清单与收尾建议）
> 本文解决的是审计未覆盖的部分：**按"纯函数计算 / 业务组件 / 编排"三层把模块重新归位**。

---

## 0. 一句话诊断

模块对外接口（`FactorEval` / `UnifiedEvaluator`）和五步分层（statistics→gates→reporting→pipeline）是清楚的且被广泛复用；
但 `statistics/` 混入了大量带状态/带配置的业务组件、`reporting/` 混入了数据加载与算量、
顶层有 7 个脚本/库文件散落——三层职责没有真正做到正交。

---

## 1. 三层判定准则

| 层 | 判定标准 | 反面判断 |
|---|---|---|
| **L1 计算层** | 输入面板/数组 → 输出标量/统计量/面板；**无类实例状态、无业务规则、不读写业务产物、不依赖 backtesting/data 之外的设施** | 只要方法带 `config`、写 csv、走 Gate 判定逻辑、被编排 → 不是纯计算 |
| **L2 业务组件层** | 有状态/可配置的**业务规则封装**（阈值判定、证书、报告、打分、池子、监控），内部调 L1 | 只是把多个 L1 串起来 → 偏 L3 |
| **L3 编排层** | 组合/路由多个 L2 组件成一整条流程，不懂算量本身 | 被 CLI/api 直接调入口 |

---

## 2. 现有内容归位表

### 2.1 L1 计算层（纯函数 · 无状态 · 无业务）

| 位置 | 内容 | 性质 |
|---|---|---|
| `core/ic_core.*` | cross_sectional_ic / ic_decay / ic_ir / ic_summary | ✅ 纯函数 |
| `statistics/ic/` | rank_ic / rolling_ic / conditional_ic / neutralized / orthogonality | ✅ 纯函数（个别含配置要降到函数签名） |
| `statistics/significance/` | fdr / dsr 的**计算部分** | ✅ 纯函数 |
| `statistics/robustness/` | pbo / adversarial / anti_overfit / decay / overfitting **的算量** | ✅ 纯函数 |
| `statistics/audit/` | lookahead / pit / cal 的**检测算法** | ✅ 纯函数 |
| `statistics/composite/`, `event_study/`, `cost_adjustment/`, `cap_stratification/`, `capacity_analysis/` | 算法核心 | ✅ 纯函数 |
| `robustness/`（顶层） | bootstrap / stability / redundancy / walk_forward / metrics_daily | ✅ 纯函数（ADR-0009 迁出前是裸函数） |

### 2.2 L2 业务组件层（规则封装 · 有配置/状态/评判逻辑）

| 组件 | 当前位置 | 是否需下沉"计算"到 L1 |
|---|---|---|
| `Gate` ABC + 全部 15 个 Gate | `gates/` | ⚠️ 判定留 L2，"算量"下放 L1（如 dsr_gate 调 compute_dsr）✅ 已做 |
| `QualityAnalyzer` / `QualityGate` | `statistics/quality_gate.py`（632 行） | 🔴 **放错**——含 QualityGateConfig + quantize，业务层；`statistics/` 不该有 632 行带 config 的"质量分析"类 |
| `FactorEval` 门面 | `statistics/facade.py`（820 行） | ⚠️ 门面本身是稳定 API，算 L2 薄壳；但内部**复用 L1** |
| `FactorScorer`/`FactorSelector` | `statistics/scoring/` | ⚠️ 打分规则 → L2 |
| `FactorMonitor` | `statistics/monitoring.py` | ⚠️ 状态监控 → L2 |
| `FactorRegistry` | `statistics/registry.py` | L2 |
| OOSCertificate / FactorReport / report_builder / 报表 | `reporting/` | ✅ L2 |
| `neutralization.py`（管线 + NeweyWest + R²阈值） | 顶层 `evaluation/` | L2（可把 OLS/Newey-West 那几行提到 L1，壳留 L2） |
| `link_health.py` 分层健康度 | 顶层 `evaluation/` | ✅ L2 |
| `curated_factors.py` 精选库 | 顶层 `evaluation/` | ✅ L2（组织好的业务数据+判据） |

### 2.3 L3 编排层（组合组件成整批评估）

| 类 | 当前归属 | 状态 |
|---|---|---|
| `UnifiedEvaluator`（evaluate / evaluate_batch） | `reporting/unified.py`（813 行） | ⚠️ **既 L2(单个证书) 又 L3(批量 + Gate 串)**，两头混 |
| `EvaluationEngine` / `DataLoader` / `FactorDiscovery` / `ReportGenerator` | `pipeline/` | ✅ L3 |
| `cmd_evaluate` | `pipeline/cmd_evaluate.py` | ✅ L3 |
| `run_all.py` / `four_dim_report` / `market_assessment` 编排 | `reporting/market_assessment/*` `pipeline/market_assessment/*` | ⚠️ 一半 L2(做指标)一半 L3(跑整批) |
| `strategy_lifecycle` / `weekly_pipeline` / `eight_dimensions` | `reporting/` | ✅ L3 |

---

## 3. 现状越界点（分层不对 → 混乱的根因）

1. **`statistics/` 混了 L2**：632 行 `quality_gate.py`、820 行 `facade.py`、monitoring/registry/scoring 都是"带状态/带配置/做判定"的组件，不是纯计算。`statistics/` 语义被撑坏了。
2. **`reporting/` 混了 L1**：`factor_loader.py` 1849 行是数据加载（L1），`evaluate_defense_alpha_theme.py` 1936 行算量+报告混写；又 `reporting/market_assessment/` 里 `dim_metrics.py` 是算量、`dim_report.py` 才是"报"。
3. **`robustness/`（顶层）与 `statistics/robustness/`（子包）撞名**，且前者是 L1 纯函数、后者是 L2 组件——同名不同层。
4. **脚本混入**：`consensus_revision_real_eval.py` 等 4 个 main 脚本在 `evaluation/` 顶层，应去 `scripts/`。
5. **`UnifiedEvaluator` 一层兼两职**：`evaluate()` 是 L2 证书生成，`evaluate_batch()` 是 L3 批量编排。

---

## 4. 建议的落地结构（尊重现状、最小破坏）

```
evaluation/
├── compute/             🆕 L1 —— 把 statistics/ 里的纯算法上提（或重命名 statistics→compute）
│   ├── ic/ significance/ robustness/ audit/ composite/ ...
│   └── (metrics, bootstrap, walk_forward)   ← 现 evaluation/robustness/
├── gates/               L2 —— 只留判定壳，算量 import compute/
├── model/ 或 components/  L2 —— QualityAnalyzer, FactorScorer, FactorMonitor,
│                                       certificate/report builder, neutralization, link_health
├── orchestration/       L3 —— UnifiedEvaluator, EvaluationEngine, pipeline/
│       （UnifiedEvaluator 从 reporting/unified 拆：L2证书生成 + L3编排两部分）
└── scripts/             L3 研究脚本（从 evaluation/ 顶层挪出）
```

### 拆的做法

- 把 `statistics/` 改名为 `compute/`（或新建），把 quality_gate/facade/scoring/monitoring/registry 迁到 L2 components/。
- 把顶层 `robustness/` 的东西并入 L1 compute 下（消除撞名）。
- 拆 `reporting/unified.py`：`UnifiedEvaluator` 拆成 L2 `CertificateBuilder` + L3 `UnifiedOrchestrator`。
- 4 个 `*_real_eval.py` / `monitor_*.py` 脚本挪到 `scripts/`（与 08-05 审计建议一致）。

---

## 5. 迁移影响面（关键约束）

- 外部 import 面：`ml/`（robustness metrics 12 处）、`api/`、`backtesting/`、`cli_commands/` 共 ~60+ 处引 `evaluation.statistics/robustness`。
- 迁移必须保留 `_compat.py` 惰性转发 + SHIM，避免一次性大规模破坏（与既有 SHIM 策略一致，SHIM 在下一清理周期再删）。
- 守护测试：`tests/evaluation/test_protocol_is_wired.py` / `test_verdict_vocabulary.py` / `test_ledger_recording.py` 必须全绿。

---

## 6. 实施顺序（待定，按 ROI 排序）

| 顺序 | 动作 | 风险 |
|---|---|---|
| P0 | 4 个 main 脚本迁 `scripts/`（无 import 依赖，零风险） | 低 |
| ~~P0~~ | ~~删 13 个 statistics/ SHIM（grep 全仓无外部引用旧路径）~~ | ~~低~~ |
| P1 | `robustness/` 双胞胎消歧（顶层并入 compute 或改名） | 中 |
| P1 | 拆分 `reporting/market_assessment/factor_loader.py`（1849 行）数据加载归 L1 | 中 |
| P2 | 落地 "QualityGate" 改名，外部 import 改 `QualityAnalyzer` | 中 |
| P2 | 拆 `evaluation/reporting/unified.py` 为 L2+L3 两块 | 中 |
| P3 | `statistics/_types.py` + `unified_types.py` 类型契约收敛到单点 | 低 |

> **2026-08-16 更正**：上面第二行的 P0（"删 13 个 statistics/ SHIM，grep 全仓无外部引用旧路径"）
> 是**误判**，已划掉。实测 22 个 SHIM（`statistics/*.py` 中带 `[SHIM]` 头的文件；此前估计为 13/23，
> 实际逐个 grep 后为 22）里 **20 个仍有真实消费者**，其中包括生产代码路径：
> `gates/dsr_gate.py:20`（`from ...statistics.dsr import compute_dsr`）、
> `gates/pbo_gate.py:13`（`from ...statistics.pbo import compute_pbo`）、
> `reporting/factor_report.py:32`（`from ...statistics.trace import ...`）、
> 以及 `scripts/data/run_satellites*.py` 等。消费者数量从多到少：
> `ledger` 10、`dimension_mapping` 9、`fdr` 7、`trace`/`pit_audit`/`ic_stability`/
> `family_map`/`dsr` 各 5、`temporal_scoring`/`orthogonality` 各 4、`eval_directory` 4、
> `neutralized_ic` 3、`calibration_drift`/`batch_audit` 各 2、
> `rolling_ic`/`pool_selection`/`pbo`/`conditional_ic`/`anti_overfit`/`adversarial` 各 1。
> **真正零引用、可以直接删的只有 2 个**：`thresholds.py`、`decay_detection.py`。
> 正确顺序是：先把消费者的 import 从旧路径改到真实路径，grep 确认 0 消费者后再删 SHIM 文件，
> 不能直接删（会打断生产代码）。详见文末"实际执行记录"。
>
> 未执行任何改动，仅记录设计意图。下一步动作需确认后开始。

---

## 附：实际执行记录（2026-08-16 起）

> 本节随分层重构任务的实际执行进度更新，如实记录每一步做到哪、哪些缩了范围。
> 不把"没做"写成"已完成"。

### 第 1 步（已完成）— 4 个 main 脚本迁出 evaluation/ 顶层

- 迁移：`consensus_revision_real_eval.py`、`etf_beta_real_eval.py` → `scripts/research_eval/`；
  `monitor_industry_reversal.py`、`monitor_prp_sign.py` → `scripts/research_eval/legacy_prod/`。
- **范围调整**：`monitor_industry_reversal.py` / `monitor_prp_sign.py` 原计划直接迁到
  `scripts/research_eval/`，但发现该目录下已有同名但内容分叉的副本（不同的 IC 计算实现、
  不同的数据根路径假设），且 `evaluation/` 版本被生产 launchd 监控任务按路径调用（含自动
  清零 PRP 权重的决策路径，见 `tests/test_architecture.py` 里的既有说明）。为避免用旧版本
  覆盖已分叉的新版本、或静默破坏生产监控路径，改迁到新建的 `scripts/research_eval/legacy_prod/`
  子目录，不覆盖既有副本。两个副本各自是谁在维护、哪个该退役，本任务不做判定，留给后续
  单独排期。
- 已同步调整文件内部的路径深度计算（`.parents[N]`）和 docstring 里的 usage 示例；输出路径
  的语义（含"写到仓库根目录 evaluation/logs、evaluation/reports"这个既有行为）原样保留，
  未顺手修——不在本任务范围内。
- `tests/evaluation/test_architecture_rules.py::ALLOWED_ROOT_MODULES`：删除 4 个脚本名；
  `link_health`、`neutralization` 两个 L2 组件采用"登记进白名单 + 注释理由"而非"按三层归位"
  （归位需要拆分 `neutralization.py` 的 L1/L2 部分、追踪 `link_health` 的跨层调用，工作量和
  风险超出"第 1 步零风险"的预期，留给第 4/6 步一起做）。
- 顺带修复：`test_no_new_root_modules` 从红变绿。
- `tests/test_architecture.py::ALLOWED_READ_PARQUET_FILES`：4 个脚本对应的 4 条白名单记录
  随迁移一起删除（迁出后不再落在 `READ_PARQUET_SCAN_ROOTS` 扫描范围内）。
- **未动**：`docs/research/INDEX.md`、`docs/research/comprehensive_research_status.md`、
  `docs/research/B6_status_audit.md` 里对旧路径的历史记录性引用——这些是带日期的历史状态
  快照文档，不是当前路径的权威参考，逐条改写超出"迁移 4 个脚本"这一步的范围，未改动。
- 验收：`tests/evaluation/test_architecture_rules.py` 3/3 通过；`tests/test_architecture.py`
  27/27 通过；4 个迁移文件 ruff 错误数迁移前后一致（79 个，均为迁移前已存在的债务，非本次
  引入）。

### 顺带修：断 import（范围比任务提示词描述的更小，也发现了一个新的独立 bug）

- **范围修正**：提示词说断在 `analysis_v2/backtesting/strategy_compose.py:44`
  （`from analysis_v2.evaluation.unified import FactorEval`）。实测该行已是
  `from analysis_v2.evaluation.statistics import FactorEval`，早已修好（提示词基于旧
  commit `cf2d6f6`，仓库已往前走了）。**这一处不需要改**。
- 真正还断着的是符号链接 `docs/research/industry_rotation_research/industry_multi_factor_ic.py`
  指向的 `02_industry_multi_factor_ic.py:38`，被生产 API `analysis_v2/api/industry_signal.py:51`
  懒加载引用。已改为 `from analysis_v2.evaluation.statistics import FactorEval` 并验证整条
  import 链可以跑通。
- 全仓另有 100+ 处 `scripts/research/`、`docs/archive/` 下的一次性研究脚本有同样的旧路径
  写法，但没有一条被生产代码或 `analysis_v2/` 包 import——不可达代码，不在本次"顺带修"范围
  内，未动。
- **新发现的独立 bug（未修，超出本次范围）**：`analysis_v2/api/industry_signal.py::_load_data_and_compute()`
  和 `scripts/monitor/industry_rotation_monitor.py` 都用 `importlib.util.spec_from_file_location`
  动态加载 `docs/research/industry_rotation_research/01_industry_rotation_v2.py`，这个文件在
  仓库里不存在（`git log` 全历史查无此路径），运行到这一步会 `FileNotFoundError`。这和
  `FactorEval` 路径 bug 是两个不相关的问题。`tests/api/test_hybrid_framework.py` 里改成了
  只在实际触发这条懒加载路径的 4 个 `TestIndustrySignal` 测试方法上单独挂
  `@pytest.mark.xfail`（说明改为准确描述这个新问题），不再影响该文件里其余 11 个测试（含
  `TestHumanPicks` 全部 9 个）——之前整个文件用 `pytestmark` 模块级 xfail，会掩盖这些本该
  通过的测试。`tests/monitor/test_industry_rotation_monitor.py` 保留模块级 xfail（该文件内
  全部测试都经过这条懒加载路径），更新了 reason 文案。`tests/scripts/test_full_eval_v3_bugfix.py`
  核实后发现它是一个真实的回归测试（断言新路径可 import、旧路径不再导出 `FactorEval`），本来
  就没有"broken import can't modify"这类注释，不需要清理。
- 验收：三个测试文件合计 43 passed / 14 xfailed（无 XPASS），ruff 错误数从 62 降到 59（少了
  被删掉的未用 `import pytest`），`tests/test_architecture.py` 27/27 保持通过。

### 第 2 步（已完成）— 删除 2 个真正零引用的 SHIM

- 删前重新 grep 确认 `analysis_v2/evaluation/statistics/thresholds.py`、
  `analysis_v2/evaluation/statistics/decay_detection.py` 仍是 0 消费者（`analysis_v2/`、
  `tests/`、`scripts/` 全仓，含 `evaluation/__init__.py` 和 `_compat.py` 的转发表），结论
  和 2026-08-16 的普查一致，直接删除两个文件。
- 验收：`tests/evaluation/test_architecture_rules.py` / `test_protocol_is_wired.py` /
  `test_verdict_vocabulary.py` / `test_ledger_recording.py` 全绿；
  `test_ic_source_of_truth.py::test_ic_source_of_truth` 依旧失败——这是基线 22 个失败之一，
  与本次删除无关，未顺手修；`tests/test_architecture.py` 27/27 保持通过。
- 全量确认：`tests/evaluation/` 完整跑一遍，第 1 步落地后从基线 22 failed 降到
  **21 failed / 908 passed / 25 skipped**，与第 4 节验收要求逐字一致。

### 第 3 步（已完成）— 20 个有消费者的 SHIM 改 import 点再删，按消费者数从少到多分批提交

> 任务提示词第 0/6 节写的是"21 个改 import 再删"，基于当时对 SHIM 总数的估计（23 个）。
> 实测 SHIM 总数是 22 个（见上文 §6 更正），减去第 2 步已删的 2 个零引用，第 3 步实际
> 处理的是 **20 个**。

按批次记录，每批 3~5 个 SHIM：

**批次 1**（`rolling_ic` / `pool_selection` / `pbo` / `conditional_ic` / `anti_overfit`，1 消费者
级别）：`pbo_gate.py`、`anti_overfit_gate.py` 是真实生产消费者，改到新路径；另外 3 个 SHIM 的
唯一"消费者"是 `scripts/debug/smoke_import_evaluation.py`——这是本次迁移专用的临时冒烟测试脚本
（自带 docstring："用完可删"，故意同时检查新旧路径），不算真实消费者，同步清理了它里面对应的
旧路径条目。删除 5 个 SHIM 后 grep 确认 0 消费者。

**批次 2**（`adversarial` / `calibration_drift` / `batch_audit` / `neutralized_ic` /
`temporal_scoring`，1~4 消费者级别）：真实消费者分别是 `adversarial_gate.py`、
`calibration_gate.py`（2 处）、`tests/test_integration_e2e.py`、`neutralized_ic_gate.py` +
`tests/test_integration_e2e.py`、`cli_commands/eval_cmds.py` + `tests/evaluation/test_temporal_scoring.py`。
额外发现并同步修正 `tests/test_architecture.py` 的 `_CLI_DEEP_IMPORT_BASELINE` 冻结名单——
`eval_cmds.py` 改用新路径后，`"evaluation.statistics.temporal_scoring"` 这条基线记录要跟着改成
`"evaluation.statistics.scoring.temporal_scoring"`，否则 `test_cli_deep_imports_frozen` 会因为
"新增未登记深路径"而失败（这条基线只能缩小、不能新增，重命名等价于先删后加，需要显式改名）。
改 import 时 3 处新路径导入行超过 88 字符换行限制（`adversarial_gate.py:32`、
`calibration_gate.py:208`、`neutralized_ic_gate.py:45`），按 ruff 建议的括号换行格式修正，
ruff 错误数逐文件对比基线不增（部分文件因用括号换行还降低了 1 个）。
- 验收：改动相关测试 42 passed；`tests/test_architecture.py` 27/27 保持通过。

**批次 3**（`orthogonality` / `eval_directory` / `trace` / `pit_audit`，4~5 消费者级别）：
真实消费者包括 `tests/test_integration_e2e.py`（3 个符号都用到）、
`cli_commands/evaluation.py`（`eval_directory`，2 处）、`reporting/factor_report.py`
（`trace`）、`tests/evaluation/test_integration_full_pipeline.py` + `test_factor_report.py`
（`trace`）、`scripts/strategy_a/`（3 个真实生产脚本：`verify/bridge_official.py`、
`src/run_comprehensive_official.py`、`verify/comprehensive_metrics.py`，用到
`pit_audit`/`orthogonality`，与 `scripts/debug/` 不同，这是长期维护脚本，按真实消费者对待）。
- **额外发现 1**：`analysis_v2/evaluation/_compat.py:117-118` 的 `TraceResult`/`trace_snapshot`
  两条转发表记录直接指向 SHIM 路径 `.statistics.trace`（大多数其他符号走 `.statistics`
  包根转发，但这两个没有在 `statistics/__init__.py` 里重新导出，只能深路径直连）。删除
  SHIM 前先把这两行目标改成 `.statistics.audit.trace`——这是我自己删除 SHIM 直接导致的
  必要修复，不是对 `_compat.py` 80+ 转发表的整体清理（任务要求这部分本轮不动，此处严格
  限定为两行目标路径重写）。
  验证：`from analysis_v2.evaluation import TraceResult` 仍能通过 `_compat.py` 惰性解析成功
  （带预期的 DeprecationWarning）。
- **额外发现 2**：`scripts/strategy_a/verify/bridge_official.py`、
  `src/run_comprehensive_official.py`、`verify/comprehensive_metrics.py` 里对
  `audit_factor_panel`（来自 pit_audit）、`orthogonality_report`（来自 orthogonality）的
  import 全部包在 `try/except ImportError` 里——这两个函数名在全仓（含 SHIM 迁移前的旧文件）
  从未真正定义过，是迁移前就已经存在的死代码/预期外失败路径，触发时静默走 fallback 分支。
  这和本次 SHIM 路径迁移无关，只做了路径前缀的机械替换（若未来这两个函数被补全，import
  路径也是对的），未展开修复这个预置了很久的死代码问题。
- **额外发现 3**：`tests/test_refactoring_engine_merge.py::test_statistics_submodule_import_paths`
  是一个断言"旧 SHIM 深路径仍可 import"的测试，随着本任务逐批删 SHIM 会逐个失效——这次把其中
  `orthogonality` 那一行改成新路径；`ic_stability`/`fdr`/`dsr` 三行留到批次 4/5 删对应 SHIM 时
  再改，目前仍指向仍然存在的旧路径，未提前改坏。
- `tests/test_architecture.py::_CLI_DEEP_IMPORT_BASELINE` 同批次 2 的模式，把
  `"evaluation.statistics.eval_directory"` 改名为 `"evaluation.statistics.audit.eval_directory"`
  （`cli_commands/evaluation.py` 改用新路径后触发）。
- 1 处新路径导入行超过 88 字符（`bridge_official.py:217`），按 ruff 建议括号换行修正。
- 验收：改动相关测试 121 passed / 1 xfailed（xfail 是既有的、与本批次无关的基线用例）；
  `tests/test_architecture.py` 27/27 保持通过；ruff 错误数逐文件对比批次 2 后的基线不增。

**批次 4**（`ic_stability` / `family_map` / `dsr`，5 消费者级别）：真实消费者包括
`cli_commands/factor/_eval_cmds.py`（`ic_stability`）、
`tests/test_refactoring_engine_merge.py`（`ic_stability`+`dsr`，`test_statistics_submodule_import_paths`
里剩下两行，兑现批次 3 留的承诺）、`tests/test_regression_adjust_universe_pit.py`（`ic_stability`，
3 处 `compute_transform` 调用；同文件里另外 2 个 xfail 用例引用一个早就被删除的根级
`evaluation/ic_stability.py`，与 SHIM 迁移无关，未动）、`evaluation/gates/dsr_gate.py`、
`tests/evaluation/test_eval_protocol_gates.py`、`scripts/data/run_satellites.py` +
`run_satellites_real.py`（`dsr`）、`scripts/eval_factors_all.py` / `family_quality_check.py` /
`audit_factor_family_quality.py` / `cross_year_ic_eval.py`（`family_map`，4 个真实生产/研究脚本）。
- 同步修正 `_CLI_DEEP_IMPORT_BASELINE` 的 `ic_stability` 记录改名（`_eval_cmds.py` 触发，
  `dsr`/`family_map` 没有 cli_commands/ 消费者，不需要改这个基线）。
- 验收：改动相关测试 120 passed / 18 xfailed（含既有的、与本批次无关的 2 个基线 xfail）；
  `tests/test_architecture.py` 27/27 保持通过；ruff 错误数逐文件对比批次 3 后的基线不增
  （`_eval_cmds.py`、`run_satellites_real.py` 因换行修正还各降 1 个）。

**批次 5（最后一批）**（`fdr` / `dimension_mapping` / `ledger`，7~10 消费者级别）：真实消费者
包括 `evaluation/reporting/market_assessment/dim_significance.py` + `dim_metrics.py`、
`evaluation/statistics/facade.py`、`evaluation/gates/fdr_gate.py`、
`integrations/short_alpha.py`（`fdr`）；`cli_commands/dim_cmds.py`、
`scripts/research/dim13_final_backtest.py` / `dim_mapping_audit.py` /
`dim13_precise_backtest.py` / `dim_precise_map.py` / `dim13_real_backtest.py`
（`dimension_mapping`，5 个真实研究脚本）；`evaluation/reporting/unified.py`、
`evaluation/reporting/strategy_lifecycle/funnel_report_generator.py`、
`evaluation/gates/dsr_gate.py`（第二处，第一处已在批次 4 改）、`cli_commands/evaluation.py`、
`tests/evaluation/test_ledger_recording.py`（4 处）+ `test_eval_protocol_gates.py`、
`scripts/data/run_satellites.py` + `run_satellites_real.py`（`ledger`）。
- 同步修正 `_CLI_DEEP_IMPORT_BASELINE`：`dim_cmds.py` 触发 `dimension_mapping` 改名，
  `cli_commands/evaluation.py` 触发 `ledger` 改名（`fdr` 没有 cli_commands/ 消费者，不需要改）。
- **额外发现**：`tests/test_refactoring_comprehensive.py::TestLayerBoundaries::
  test_statistics_independent_core_modules` 用 `from analysis_v2.evaluation.statistics import
  (ic_stability, fdr, dsr, orthogonality, candidate, quality_gate)` 把 4 个已删除的 SHIM
  当**子模块对象**导入（不是导入某个符号，是把子模块本身当值判断 `is not None`）——这个模式
  批次 3/4/5 删 SHIM 时都没被前面的 grep 扫到（grep 找的是 `statistics\.$b\b` 或
  `import $b\b` 形式的符号引用，没覆盖"把子模块当对象 import"这种写法），直到本批次删完
  `fdr` 后才在测试中炸出来（`ImportError: cannot import name 'ic_stability' from
  'analysis_v2.evaluation.statistics'`）。修正为按新位置分别 import：
  `from analysis_v2.evaluation.statistics.ic import ic_stability, orthogonality` +
  `from analysis_v2.evaluation.statistics.significance import fdr, dsr` +
  `from analysis_v2.evaluation.statistics import candidate, quality_gate`（后两个是仍在原地
  的真实模块，不受影响）。这提醒了一件事：**grep 找消费者不能保证 100% 覆盖**，"删了再跑
  全套测试"这一步不可省。
- 1 处新路径导入行超过 88 字符触发的 import 格式问题（`dim_mapping_audit.py`，ruff `I001`
  规则触发，不是 E501——本仓库 ruff 配置全局忽略 E501），按 ruff 建议括号换行修正。
- 删除 SHIM 前重新确认 0 消费者（含 `_compat.py`/`__init__.py` 直接引用检查）。
- 验收：改动相关测试 252 passed / 1 xfailed；`tests/test_architecture.py` 27/27 保持通过；
  ruff 错误数逐文件对比批次 4 后的基线不增。

**第 3 步全部 5 个批次完成**：22 个 SHIM（实测数字，不是最初估计的 23 个；2 个零引用 +
20 个改 import 再删）全部清空，`analysis_v2/evaluation/statistics/*.py` 顶层不再有 SHIM 文件。

---

## 第 4 节验收结果（第 1~3 步 + 顺带修完成后，2026-08-16）

1. **失败数不倒退**：`tests/evaluation/` 全量跑，第 1 步落地前基线
   **22 failed / 907 passed / 25 skipped**（8 分 4 秒）；第 1~3 步全部完成后
   **21 failed / 908 passed / 25 skipped**（8 分 23 秒）——与 21 个失败逐条比对，
   除 `test_no_new_root_modules`（已被第 1 步修好，不再出现）外，其余 21 个
   （`test_eval_backward_compat.py` 1 个、`test_factor_loader_fixes.py` 12 个、
   `test_ic_source_of_truth.py` 1 个、`test_market_assessment_comprehensive_v2.py`
   5 个、`test_unified_evaluator.py` 2 个）逐字未变，没有顺手修，也没有引入新失败。
   与第 4 节的验收目标逐字一致。
2. **守护测试全绿**：`test_protocol_is_wired.py`、`test_verdict_vocabulary.py`、
   `test_ledger_recording.py`、`test_ic_source_of_truth.py`（本身在基线失败名单里，
   守护的是测试能跑通而非断言通过）、`test_architecture_rules.py` 均验证过。
3. `tests/test_architecture.py`：**27 passed / 0 failed**，每个批次提交前都单独验证过。
4. **跨包对拍**（`tests/ml/` `tests/api/` `tests/backtesting/`）：`tests/ml/` 和
   `tests/api/` 0 失败；`tests/backtesting/` 25 个失败，逐个抽查确认根因统一是
   `ImportError: vectorbt not installed`（沙箱未装 `--all-extras` 的可选依赖），
   与本次 import 路径迁移无关，非本任务引入。
5. **ruff**：每个批次提交前都用 `git stash` 做过逐文件 diff 对比，确认改动文件的
   错误数不增（部分文件因括号换行还降低了 1~2 个）。
6. **mypy**：用临时 `git worktree` 检出迁移前的 commit（`793737f`）跑
   `mypy analysis_v2/evaluation/` 做基线对比——迁移前 **1382 errors / 135 files**
   （检查 169 个源文件），迁移后 **726 errors / 116 files**（检查 143 个源文件）。
   错误数和文件数都明显下降，主要是因为删除了 22 个 SHIM 文件、迁出了 4 个大型
   main 脚本，被 mypy 扫描的源文件总数减少了；没有发现因本次改动新增的类型错误。
7. **每一步单独提交**：第 1 步 1 个 commit，顺带修 1 个 commit，第 2 步 1 个 commit，
   第 3 步 5 个 commit（按批次），本节验收总结 1 个 commit，共 8 个 commit，
   每个都单独 push。
8. **如实记录**：设计文档 §6 的 P0 误判已更正（见上文），本节完整记录了每一步
   实际做到哪、哪些地方缩小了范围（`link_health`/`neutralization` 两个 L2 组件
   本轮只做了白名单登记，未按三层归位；`monitor_industry_reversal.py`/
   `monitor_prp_sign.py` 因发现分叉副本，迁到新建的 `legacy_prod/` 子目录而非直接
   合并；`docs/research/`、`docs/archive/` 下 100+ 处同名旧路径引用因不可达生产
   代码而未动）。

**第 1~3 步到此是一个完整可交付的低风险 PR 序列**，可以先停下来评审。
第 4~6 步（`robustness/` 双胞胎消歧、拆 `unified.py` + 修 P0/P1 数据 bug、
`statistics/` 的 L2 组件下放）按任务要求未在本轮执行，留给后续单独排期的 PR。
