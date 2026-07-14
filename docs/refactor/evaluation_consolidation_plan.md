# Evaluation 模块整治方案 — 入口收口与内容归组

> 背景：`evaluation/` 已在 2026-07-03 做过一轮分层重构（拆出 `statistics/` / `gates/` /
> `reporting/` / `cli/`），骨架方向正确，但持续加代码之后又长出新的乱象：入口不唯一、
> 命名撞车、`__init__.py` 塞成大杂烩、`statistics/` 内部仍是 60+ 文件平铺。
> 本方案基于对现有 140+ 文件 / 约 3.85 万行代码的实地核查（见「现状核查记录」），
> 给出全量修复路径。

---

## 0. 目标形态

全模块只讲一个故事，五步流水线，每步一个子包、一个门面：

```
数据面板 (core/panel, data/panel_loader)
   ↓
statistics/   "量" —— 只算数字，输入面板、输出统计量，零副作用
   ↓
gates/        "判" —— 拿统计量对照阈值，输出 pass/fail
   ↓
reporting/    "报" —— 汇总成证书/报告/图表，唯一允许依赖 backtesting 的地方
   ↓
pipeline/     "串" —— 编排以上三层（现 evaluation/cli/ 改名而来）
```

对外只有一个入口 `UnifiedEvaluator`，一个证书体系（`FactorCertificate` 为主，
`OOSCertificate` 是其子证书，`CertificatePackage` 是序列化打包）。任何新功能进来，
先回答"你是量、判、报、串里的哪一步"，就知道该放哪个子包。

---

## 1. 现状核查记录

### 1.1 规模

- `evaluation/` 下 `.py` 文件 140+ 个，约 38,505 行（`find ... | wc -l` 实测）。
- `statistics/` 子包本身已 60+ 个文件，仍是扁平结构。

### 1.2 已完成的分层（2026-07-03，见 `evaluation_reorganization.md` / `refactor/evaluation_split.md`）

| 子包 | 职责 | 依赖规则 |
|------|------|----------|
| `statistics/` | Layer 1 纯因子统计 | 只能依赖 `core/`、`data/` |
| `gates/` | 可插拔质量门（12 个 Gate） | 只能依赖 `statistics/`、`core/`；`oos_gate.py` 对 `reporting` 有唯一的 lazy-import 例外 |
| `reporting/` | Layer 1→2 报告/证书 | 唯一允许依赖 `backtesting/` 的地方 |
| `cli/` | 评估流程编排 | 无限制 |
| `protocol/` | 序列化契约（`v1.yaml`） | — |

该分层规则是对的，问题是**没有机器守门**，之后新增代码陆续违反或绕开了它。

### 1.3 具体问题（均已用 `grep`/`rg` 核实调用方数量）

| # | 问题 | 证据 |
|---|------|------|
| 1 | **两个"统一入口"并存** | `evaluation/unified.FactorEval`（14 处调用方：cli_commands、mining、visualization 等）与 `evaluation/reporting/unified.UnifiedEvaluator`（12 处调用方，`evaluation/__init__.py` 的官方入口）功能不同但都自称"统一入口"，新代码无法判断该用哪个 |
| 2 | **`QualityGate` 命名撞车** | `statistics/quality_gate.py`（600 行，真正干活的类）与 `gates/quality_gate.py`（85 行，`QualityGateWrapper`）同名不同职责；另有 `statistics/factor_quality/` 与 `statistics/data_quality/` 两套"质量"体系，四者边界无文档说明 |
| 3 | **`evaluation/__init__.py` 是 164 行大杂烩** | 直接导出 80+ 个符号，混合"推荐入口"和"12+ 个旧路径 `__getattr__` 惰性转发兼容垫片"两种职责，读者无法一眼看出新代码该 import 什么 |
| 4 | **`statistics/` 内部仍是 60+ 文件平铺** | 早前的重组方案里提过"内部再分组"（IC系/FDR系/质量系/审计系分子包）但从未真正落地，独立文件仍在包根平铺 |
| 5 | **`market_assessment/` 同名两处** | `evaluation/market_assessment/`（2 文件，编排外壳）与 `evaluation/reporting/market_assessment/`（13 文件，计算内核）同名易被误判为重复代码 |
| 6 | **根目录游离散件，部分已死** | `conditional_ic.py`(2 调用方)、`rolling_ic.py`(**0 调用方**)、`event_study.py`(3)、`cost_adjustment.py`(1)、`curated_factors.py`(**0 调用方**)、`quarterly_reeval.py`(1) 平铺在 `evaluation/` 根目录，未归入任何主题子包 |
| 7 | **"维度"概念三套并存** | `statistics/dimension_mapping.py`（13 维）、`reporting/eight_dimensions.py`（8 维）、`reporting/market_assessment/four_dim_report.py`（4 维）各自定义因子→维度映射，无统一数据源 |
| 8 | **`evaluation/cli/` 与 `cli_commands/` 同名易混** | 前者是评估流程编排引擎库（`EvaluationEngine`/`DataLoader`/`ReportGenerator`），后者才是真正的 CLI 参数解析层，两者都叫"cli" |
| 9 | **超大文件系单次研究脚本混入框架** | `reporting/evaluate_defense_alpha_theme.py`（2009 行，单课题脚本）、`reporting/market_assessment/factor_loader.py`（1815 行，职责未拆分） |
| 10 | **垫片无退役日期** | `panel_utils.py` 等历史兼容层已存在超过一年未清理，是"只加不退"的典型 |

---

## 2. 修复方案（六阶段）

### 阶段 0：立规矩，防止再烂（先做，半天）

1. 加依赖检查（CI 用例，跑 `rg` 断言零命中，已知例外白名单化）：
   - `statistics/`、`gates/` 禁止 import `reporting/`、`backtesting/`、`mining/`、`ml/`
     （`gates/oos_gate.py`、`statistics/fast_batch_evaluator.py` 两处 lazy-import 记为已知例外）。
   - `evaluation/` 根目录禁止新增顶层 `.py`（散件只减不增，阶段 3 收尾后生效）。
2. `evaluation/__init__.py` 的 `__all__` 数量设上限（建议 20），CI 超限报错。

这一步不动业务代码，是后续阶段的安全网。

### 阶段 1：入口收口（收益最大，1~2 天）

1. **合并两个统一入口**：`FactorEval` 的方法本质是 `statistics/` 的薄门面，改造为
   `statistics/` 包级门面（或 `statistics/facade.py`），`evaluation/unified/` 整包保留为
   转发垫片并打 `DeprecationWarning`。对外口径统一为："算单项指标用
   `evaluation.statistics` 门面，走完整评估流程用 `UnifiedEvaluator`"。
2. **拆 `evaluation/__init__.py`**：仅保留约 15 个核心符号
   （`UnifiedEvaluator`、`FactorSpec`、`FactorCertificate`、`UnifiedConfig`、
   `Gate`/`GateRegistry`/`register_gate`、`GateResult`/`GateContext`），
   文件头加上第 0 节的流水线图。其余 60+ 旧导出移入 `evaluation/_compat.py`，
   由 `__getattr__` 统一委托并打 `DeprecationWarning`。
3. **命名去重**：`statistics/quality_gate.py` 中的类改名为 `QualityAnalyzer`
   （原名保留一个弃用周期的别名），"Gate" 一词之后只用于 `gates/` 下实现 Gate 接口的类；
   `evaluation/cli/` 改名 `evaluation/pipeline/`，原路径留转发 `__init__`。

### 阶段 2：`statistics/` 内部按主题成组（2~3 天，纯移动）

| 子包 | 收纳文件 | 回答的问题 |
|---|---|---|
| `ic/` | `neutralized_ic`, `ic_stability`, `factor_correlation`, `orthogonality`, `factor_returns`, 根目录 `conditional_ic`/`rolling_ic` | 预测力多强、是否雷同 |
| `significance/` | `fdr`, `dsr`, `thresholds` | 多少因子是真的 |
| `robustness/` | `overfitting`, `anti_overfit`, `adversarial`, `pbo`, `decay_detection` | 是否过拟合、会不会衰减 |
| `quality/` | `factor_quality/` → `quality/factor/`，`data_quality/` → `quality/data/` | 数据/因子干不干净 |
| `audit/` | `audit`, `batch_audit`, `pit_audit`, `trace`, `ledger`, `eval_directory` | 算过什么、可否追溯 |
| `scoring/` | `scoring`, `temporal_scoring`, `pool_selection`, `dimension_mapping`, `family_map` | 怎么打分、怎么归类 |
| 包根 | `_types`, `registry`, `candidate`, `fast_batch_evaluator`, `monitoring`, `regime/`, `composite/`, `calibration*` 归拢 | 基础设施 |

每个被移动文件在旧路径留一行转发，一个版本周期后删除。`robustness/__init__.py` 需用
docstring 写清 overfitting/anti_overfit/adversarial/pbo 四者的分工差异（模型级 vs 因子级、
是否用 Bootstrap 等）。

### 阶段 3：根目录散件归位（1 天）

- `rolling_ic.py`、`curated_factors.py`：0 外部调用方，核实后直接删除或按需并入阶段 2 的对应子包。
- `conditional_ic.py`、`event_study.py`、`quarterly_reeval.py`、`cost_adjustment.py`：
  按主题移入阶段 2 的子包。
- `panel_utils.py`：已是转发垫片，纳入 `_compat.py` 统一管理退役时间表。
- 根目录 `market_assessment/`（编排外壳）并入 `evaluation/pipeline/market_assessment.py`
  （其本质就是编排逻辑），消除与 `reporting/market_assessment/` 的同名歧义。

阶段 3 完成后，阶段 0 的"根目录禁止新增顶层 `.py`"规则正式生效。

### 阶段 4：`reporting/` 减重与"维度"概念统一（2 天）

- `evaluate_defense_alpha_theme.py`（2009 行，单课题研究脚本）：按仓库 `scripts/` 治理规范
  迁出框架代码目录，可复用逻辑留在 `reporting/`，脚本本体移至 `scripts/research/`。
- `market_assessment/factor_loader.py`（1815 行）：按"加载 / 对齐 / 缓存"拆分为多文件。
- 统一"维度"数据源：`dimension_mapping.py`（13 维映射表）作为唯一因子→维度映射来源，
  `eight_dimensions.py`（8 维）与 `four_dim_report.py`（4 维）改为对同一映射表做不同粒度聚合，
  不再各自维护独立映射。

### 阶段 5：证书与协议对齐（1 天）

- 在 `unified_types.py` docstring 中明确三个"证书"关系：
  `FactorCertificate`（总证书）⊃ `OOSCertificate`（OOS 环节子证书）
  → `CertificatePackage`（落盘打包格式），`protocol/v1.yaml` 是其序列化契约。
- `reporting/package_protocol.py` 与 `protocol/` 中重叠的协议代码合并，统一归 `protocol/`。

### 阶段 6：垫片退役时间表（持续）

所有兼容层（`_compat.py`、`unified/` 转发、阶段 2/3 的移动转发）登记在一张表里，
写明「引入版本 / 计划删除版本」，每季度按 `DeprecationWarning` 实际触发情况清理一次。
`panel_utils.py` 垫片已存在超过一年未清，是本方案要打破的先例。

---

## 3. 执行顺序与验收

顺序：**阶段 0 → 1 → 2 → 3 → 4 → 5 → 6（持续）**。0、1 做完收益已过半（消除"两个入口"
和"__init__.py 大杂烩"两个最影响新人上手的问题）；2、3 是纯机械移动，风险低；
4 动的代码最重，放在阶段 0 的守门规则生效之后做最安全。

每阶段统一验收：

```bash
pytest -v -m "not slow"
ruff check . && ruff format .
mypy analysis_v2/
# 阶段 0 的依赖检查规则：零新增违规
# smoke import：把现有 26 个外部调用方用到的 import 路径全部过一遍
```

## 4. 不做的清单

| 不做 | 理由 |
|---|---|
| 不新建 `evaluation` 之外的顶层模块（如 `research/`） | 只在 `evaluation/` 内部收口，不增加仓库整体结构复杂度 |
| 不移动 `backtesting/` 到 `evaluation/` 下 | 二者边界已有专门文档（`evaluation_layers_architecture.md`）说明，维持独立 |
| 不删除任何旧导出，只转发+弃用告警 | 26 个外部调用方分布在 cli_commands/mining/visualization/tests 等多处，直接删除风险不可控 |
| 不在阶段 4 之前动 `evaluate_defense_alpha_theme.py` 的业务逻辑 | 先保证依赖规则生效，再动大文件，避免边做规则边改业务的混合风险 |
