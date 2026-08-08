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
| P0 | 删 13 个 statistics/ SHIM（grep 全仓无外部引用旧路径） | 低 |
| P1 | `robustness/` 双胞胎消歧（顶层并入 compute 或改名） | 中 |
| P1 | 拆分 `reporting/market_assessment/factor_loader.py`（1849 行）数据加载归 L1 | 中 |
| P2 | 落地 "QualityGate" 改名，外部 import 改 `QualityAnalyzer` | 中 |
| P2 | 拆 `evaluation/reporting/unified.py` 为 L2+L3 两块 | 中 |
| P3 | `statistics/_types.py` + `unified_types.py` 类型契约收敛到单点 | 低 |

> 未执行任何改动，仅记录设计意图。下一步动作需确认后开始。
