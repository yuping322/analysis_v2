# `analysis_v2/evaluation/` — 分层与混乱度重估

> 评估日期：2026-08-05
> 对象：`analysis_v2/evaluation/` 模块
> 评估视角：代码分层是否成立、内部混乱度（重复文件 / 命名冲突 / 文件归类 / 职责杂糅）

## 体量速览

| 指标 | 数值 |
|---|---|
| Python 文件 | **169** 个 |
| 总行数 | **~39,000** 行（AGENTS.md 标注 ~44k）|
| 子目录 | 14（含 `__pycache__` / `data_cache/` / `logs/`）|
| 单文件 > 500 行 | 12 个 |
| 顶层散落 `.py` 文件 | 11 个（`_*`、`*.py`、4 个监视/评估脚本）|

正式子包五个：`statistics/`（1.8 MB / 39 文件）、`reporting/`（964 KB / 28 文件）、`pipeline/`（280 KB / 11 文件）、`gates/`（252 KB / 17 文件）、`protocol/`（48 KB）、`robustness/`（116 KB / 6 文件）。

---

## 一、架构分层（设计意图 vs 实际）

### 设计意图（README.md + `__init__.py` docstring）

清晰的五步管道，单向依赖：

```
statistics/   "量" → gates/    "判" → reporting/ "报" → pipeline/ "串"
```

声明的不变量：

- `statistics/` 只依赖 `core/data/factors`，**不能** import `backtesting` / `reporting`
- `gates/` 只用 `statistics + core`
- `robustness/` 同 Layer 1
- `reporting/` 是唯一可依赖 `backtesting` 的层
- 全模块对外只有 `UnifiedEvaluator` + `FactorEval` 两个入口

### 实际状况：分层**部分成立，但有 5 处破口**

| 破口 | 证据 | 严重度 |
|---|---|---|
| 1. `__init__.py` 通过 `_compat.py` 重导出 **80+ 历史符号** | `_compat.py:18-134` 全是 `.statistics.X` 转发，访问触发 DeprecationWarning | 中 |
| 2. `reporting/evaluation_backtest_bridge.py`（244 行）在 reporting 直接桥接 backtesting | README 已承认 reporting 是"唯一允许依赖 backtesting 的地方"，是设计内 | 低（合规）|
| 3. **`backtesting/strategy_compose.py:44` 写 `from analysis_v2.evaluation.unified import FactorEval`，但 `reporting/unified.py` 没有该符号** | grep 验证：`reporting/unified.py` 不含 `FactorEval`，只有 `UnifiedEvaluator`。实际 `FactorEval` 在 `statistics/facade.py` | **高 — 已断的别名** |
| 4. `gates/` 与 `statistics/` **同名同效双重家**：`gates/quality_gate.py`（97 行）wrap `statistics/quality_gate.py:QualityGate`，又新增 `QualityGateWrapper` | 二者各自有 `quality_gate` 模块名，README 解释这是"封装"，但同一文件名出现在两个子包是导航地雷 | 中 |
| 5. `robustness/` 与 `statistics/robustness/` **同名包双重家** | 两个 `robustness/`：顶层 `evaluation/robustness/`（6 文件，boot/walk_forward/capacity）vs `evaluation/statistics/robustness/`（6 文件，overfitting/adversarial/anti_overfit/pbo）| **高 — 命名冲突** |

---

## 二、混乱度诊断（按维度）

### 🔴 严重混乱 1：`statistics/` 顶层有 **20 个 [SHIM] 重复文件**

`statistics/` 顶层存在 20+ 个 17 行的纯 re-export 垫片，注释统一写"计划下下个清理周期删除"：

- `orthogonality.py` / `rolling_ic.py` / `pbo.py` / `overfitting.py` / `fdr.py` / `dsr.py`
- `adversarial.py` / `anti_overfit.py` / `ledger.py` / `trace.py` / `pit_audit.py` / `eval_directory.py`
- `batch_audit.py` / `neutralized_ic.py` / `ic_stability.py` / `conditional_ic.py` / `decay_detection.py`
- `calibration_drift.py` / `family_map.py` / `pool_selection.py` / `temporal_scoring.py` / `dimension_mapping.py` / `thresholds.py`

实际重定向关系（grep `DUP:` 验证）:

```
statistics/overfitting.py       ↔ statistics/robustness/overfitting.py
statistics/fdr.py               ↔ statistics/significance/fdr.py
statistics/rolling_ic.py        ↔ statistics/ic/rolling_ic.py
statistics/trace.py             ↔ statistics/audit/trace.py
statistics/ledger.py           ↔ statistics/audit/ledger.py  ← 全文复制 163 行，再 re-export
... 共 22 对
```

特别恶劣的是 `statistics/ledger.py`：**163 行完整拷贝了 audit/ledger.py 的实现** + 文件末尾 `warnings.warn(...DeprecationWarning)` + `from ...audit.ledger import *` —— 是**双份实现并存**，不是简单的 re-export。`statistics/__init__.py` 实际上从 audit/ 才导入真 `Ledger`，但旧路径仍可见，存在三个独立入口。

影响：

- 任何 `grep -r "Ledger"` / `grep -r "OverfittingDetector"` 会命中**两个**位置
- 新代码不知道该 import 哪个，老代码遗留 import 进的是会触发 DeprecationWarning 的版本
- IDE 的"Go to Definition" 跳到 SHIM 而非真实现

### 🔴 严重混乱 2：分层断链 / 同名包

**两个 `robustness/`**：

- `evaluation/robustness/` — ADR-0009 从 `ml.platform.evaluators` 迁出的"通用稳健性数学"（bootstrap/walk_forward/capacity/redundancy/stability/metrics_daily）
- `evaluation/statistics/robustness/` — 属于 `statistics/` 子包内部，专门做"对抗验证/过拟合"（adversarial/anti_overfit/overfitting/pbo/decay_detection）

这两个 `robustness/__init__.py` 都称自己是 "Layer 1"，名字一样，内容语义不重叠但**"robustness" 这个词歧义**：粗看 `evaluation.robustness.X` 和 `evaluation.statistics.robustness.X` 你不知道是同一家的两侧还是孤儿兄弟。`README.md` 子包结构甚至**漏写了 `evaluation/robustness/`**，与 `__init__.py` 实际导出 `from .robustness import` 自相矛盾。

**"cli/" 在 README 仍写，但实际目录是 `pipeline/`** — README L70：`cli/  编排层：批量因子缓存评估管道`，实际目录是 `pipeline/`（`pipeline/__init__.py` docstring 写 "原 evaluation/cli/ 改名而来"），README 没同步。

### 🟡 中度混乱 3：顶层散落文件 + 数据文件入侵

`evaluation/` 根目录直接躺着：

**11 个 Py 文件**（不在任何子包）：

- `_compat.py`（154 行，全表手工维护）
- `_constants.py`, `_utils.py`, `panel_utils.py`（23 行纯转发 core/panel）
- `pool_filters.py`（99 行，独立功能）
- `unified_types.py`（403 行 protocol 类型，应该在 `protocol/`）
- `link_health.py`（363 行）
- `neutralization.py`（357 行，statsmodels 实现）
- `curated_factors.py`（283 行）

**4 个数据/分析脚本**（应在 `scripts/research_eval/`）：

- `consensus_revision_real_eval.py`（465 行 `#!/usr/bin/env python3`）
- `etf_beta_real_eval.py`（188 行 shebang）
- `monitor_industry_reversal.py`（316 行 shebang）
- `monitor_prp_sign.py`（224 行 shebang）

这 4 个脚本是 `analysis_v2/evaluation/*.py` 直接执行，但它们已同时在 `scripts/research_eval/` 有副本（`monitor_industry_reversal.py` / `monitor_prp_sign.py` 被外部 import 的真实路径都是 **scripts/**）。**双份存在 → 修改一处另一处不跟**。

**6 个数据文件直接在 evaluation/ 根目录**：

- `cross_asset_correlation_matrix.csv` / `cross_asset_coverage.csv` / `cross_asset_distribution.csv` / `cross_asset_high_corr_pairs.csv` / `cross_asset_ic_results.csv` / `cross_asset_summary.json`

模块根目录里躺数据文件违反 AGENTS.md 路径约定（数据应写 `data_cache/temp/...`）；这些是该模块某次跑 `cross_asset_gate` 留下来的散落结果，没清理。

**还有自己挂的子目录 `data_cache/` 和 `logs/`** — `evaluation/data_cache/`、`evaluation/logs/` 在模块内部，违背 `core/config.py` 统一路径常量。

### 🟡 中度混乱 4：内部层级标注自相矛盾

`statistics/registry.py:2` 注释 "Layer 8: Factor Library Management"，`statistics/monitoring.py:2` 注释 "Layer 9: Production Monitoring"，但 AGENTS.md 把 evaluation 整体定义为 Layer 1。这两个文件还停留在 9 层架构时期的旧标识，已经无人维护。

### 🟡 中度混乱 5：`reporting/` 体型爆炸但语义杂糅

`reporting/`（964 KB）实际容量超过 `gates/` + `protocol/` 之和，承载：

- 真正的"报告"：`factor_report.py`, `report_builder.py`, `oos_certificate.py`, `eight_dimensions.py`
- **agent 编排**：`unified.py`（813 行）— `UnifiedEvaluator` 全权加载 close、应用 pool_filters、调 backtest、出证书、记 ledger。这是**`pipeline/` 的本职**，但跑到 reporting 里了。
- **市场评估**：`market_assessment/` 子包（factor_loader 1849 行 / four_dim_report / dim_metrics / charts / run_all）— 这是"四维评分体系"，与"因子评估"是另一条业务线
- **策略生命周期**：`strategy_lifecycle/`（funnel / tracker）— 这更接近 `strategies/` 域
- **巨型单文件**：`evaluate_defense_alpha_theme.py` 1936 行 — 比顶层 `unified_types.py` 大 5 倍，是另一个"全流程评估器"

README 说 reporting "可以依赖 backtesting"，但实际 reporting 承担了"编排+证书+市场评估+策略生命周期"四件不同语义的事。`pipeline/` 反而更轻（280 KB），只做"批量评估管道"。

### 🟡 中度混乱 6：`pipeline/` 与 `reporting/unified.py` 职责打架

```
pipeline/engine.py        EvaluationEngine.run_quick / run_chunked / evaluate_batch
reporting/unified.py     UnifiedEvaluator.evaluate / evaluate_batch / quick_scan
```

两个 "Evaluator" 类名平级，都做 evaluate_batch。README 自己 footnote 解释："`evaluation/cli/` 独立的大规模离线因子普查管道，**不出 FactorCertificate**"。即一个是出证书、一个不出证书。但对外都是 "EvaluationEngine"/"UnifiedEvaluator"，调用方难记。

### 🟢 轻度混乱 7：`_compat.py` 单文件维护 80+ 条目

`_compat.py` 是手工 dict 写死的转发表，每加一个 statistics 新符号要同步它在 `_COMPAT` 里登记。无单测覆盖每条 entry。一旦移除某 SHIM 但忘改 `_compat`，运行时断裂。

---

## 三、混乱根因

| 现象 | 根因 |
|---|---|
| 22 个 SHIM 文件未清 | 评注都是"计划下下个清理周期删除"，但下下个周期没来过 |
| `statistics/robustness/` 与 `evaluation/robustness/` 同名 | ADR-0009 是后迁出的，没和已有的 statistics/robustness/ 协调命名 |
| README 漏写 `evaluation/robustness/` 协议 | 文档落后于代码（ADR-0009 落地后 README 没更新）|
| 4 个脚本与 `scripts/research_eval/` 同名复制 | 同名脚本两份，源从未明确 |
| Level 8/9 旧注释 | 来自 9 层架构时代，AGENTS.md 改 Layer 1 后这两文件被漏改 |
| `reporting/` 杂糅 4 件事 | 历史上 reporting 一直被当"什么都可以塞的下游层"，缺乏再切分 |
| cross_asset_*.csv 散落根目录 | 临时跑脚本生成留在原地，没人清 |

## 四、可信度残留

虽然混乱，仍有**真守住的硬约束**（比很多模块强）：

1. **依赖方向大体正确**：未发现 `statistics/` 反向 import `reporting/`/`backtesting/`（grep 验证 0 hit）
2. **协议锁阈值**：`protocol/v1.yaml` + `tests/evaluation/test_protocol_is_wired.py` 真在跑
3. **裁决词汇统一**：`tests/evaluation/test_verdict_vocabulary.py` 锁 PASS/WEAK/FAIL/SKIP
4. **出证书→必然可记账**：`tests/evaluation/test_ledger_recording.py` 守住
5. **构建期图与代码同步**：改阈值须改 v1.yaml + 证书出验 → 单一信任源没破

## 五、量化混乱度评分

| 维度 | 评分 | 说明 |
|---|---|---|
| 分层清晰度 | 6/10 | 设计意图明确，实际有 5 处破口（一处已断别名）|
| 命名一致性 | 5/10 | 双 `robustness/` + 双 `quality_gate` + cli↔pipeline 文档不同步 |
| 代码冗余度 | 4/10 | 22 个 SHIM + 1 个全文件复制 Ledger + 4 个脚本双份 |
| 文件归类整洁 | 3/10 | 11 个根散文件 + 6 个根散数据 + 自挂 data_cache/logs |
| 内容杂糅 | 5/10 | reporting 内含 4 件不同事，pipeline vs UnifiedEvaluator 重职能 |
| 总体可维护 | 4.5/10 | 文件量大，新人定位成本高，主要靠守护测试兜底 |

## 收尾建议（未执行，仅记录）

> 注：以下均为建议项，当前未执行任何改动。

1. **真删 22 个 SHIM**：跑一次 grep 找所有外部 import 点，统一改新路径，删 SHIM 与 `_compat.py` 中的对应条目
2. **重命名 `statistics/robustness/` → `statistics/overfit/`**（或 `evaluation/robustness/` 改名 `evaluation/robustness_math/`），消歧
3. **README 同步**：加 `evaluation/robustness/` 条目，删 `cli/`，更新行数估算
4. **散文件归类**：`unified_types.py` → `protocol/`；4 个 `*_real_eval.py` → `scripts/research_eval/`（删本处副本）；6 个 `cross_asset_*.csv` → `data_cache/temp/...` 创建 run_id 目录
5. **`reporting/` 内部切分**：把 `market_assessment/` 与 `strategy_lifecycle/` 提到 `evaluation/` 顶层子包（它们不是"reporting"），把 `unified.py` 的编排部分挪到 `pipeline/`
6. **修 `backtesting/strategy_compose.py:44` 的断链**：`from analysis_v2.evaluation.unified import FactorEval` 改为 `from analysis_v2.evaluation.statistics import FactorEval`（实际位置）