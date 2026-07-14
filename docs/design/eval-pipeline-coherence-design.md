# 评估管道一致性设计（一次把评估能力做顺）
> **状态**: Phase 1-3 已实施，Phase 4-5 部分实施 | **类别**: 架构 | **更新**: 2026-07-14

> 范围：只看框架与代码层面的评估策略与逻辑。不涉及数据回填、不涉及因子合并。
> 前置文档：`docs/design/eval-backtest-refactor-design.md`（模块整理，已部分完成）、
> `docs/plans/plan_20260702_freeze_baseline.md`（协议冻结计划）。
> 本文解决的是它们都没覆盖的问题：**组件都在，但没接成一条逻辑自洽的管道**。

---

## 实施状态（2026-07-14）

在不依赖真实数据、不做因子合并的前提下完成了代码层实施，全部用合成面板验证：

| Phase | 状态 | 说明 |
|-------|------|------|
| 1 协议接线 | ✅ 完成 | `UnifiedConfig.from_protocol()`；`UnifiedEvaluator()` 默认走此路径；DSR/OOS 阈值改为协议派生；新增 `tests/evaluation/test_protocol_is_wired.py` |
| 2 Gate 语义修正 | ✅ 完成 | `GateResult.status/severity/payload`；Gate 分 `scope=factor/batch`；FDR 移出单因子管道；DSR SKIPPED 处理；补 `NeutralizedICGate`/`CostGate`；修了 `ctx.factor_name` 崩溃 bug 和两处 pandas 真值歧义 bug |
| 3 裁决统一 | ✅ 完成 | 词汇统一为 PASS/WEAK/FAIL/SKIP；`_gate_impact` severity 驱动裁决；记账下沉进 `evaluate(record=...)`；Ledger 加了按路径的线程锁（`evaluate_batch` 并发写账本会破坏哈希链，之前没人触发过这个并发路径） |
| 4 入口收敛 | 🟡 部分 | 新增 `pool_filters.py` 给协议的池过滤第一次一个可执行实现，接入 `_load_close`；`evaluation/cli/EvaluationEngine` 核实后**发现已经在调 UnifiedEvaluator**（无需改动）；`scripts/` 治理守护测试（冻结 27 个 eval_*/assess_* 脚本基线）。**未做**：`FactorSpec.resolve()` 仍耦合 quantgpt DataProvider（风险太高，没有集成测试能验证改动不破坏依赖它的调用方）；`evaluation/unified/`（FactorEval 门面）与 `evaluation/reporting/unified.py`（UnifiedEvaluator）两个"unified"命名并存的问题未解决 |
| 5 锁定 | ✅ 完成 | 三个不变式的守护测试（`test_protocol_is_wired.py`/`test_verdict_vocabulary.py`/`test_ledger_recording.py`）+ README 重写 |

**范围内的关键取舍**（与本文档最初草稿的差异，均为实施时基于风险评估的调整）：
- Gate 构造器**没有**删除默认值强制显式注入（原计划 1.2）——改为默认值本身在模块加载时从 `load_protocol()` 计算（如 `dsr_gate.DSR_THRESHOLD`），零参数构造仍然可用且和协议一致，避免破坏散落各处的直接 `Gate()` 调用。
- `GateRegistry.instantiate_all` **没有**改成失败就 raise（原计划 2.5）——单个 Gate 挂了不该让整条评估管道不可用；改为把日志级别从 warning 升到 error，避免被日志过滤掉。
- `evaluate(record=...)` 默认 `False` 而非批量默认全记账——探索性调用不该默默污染共享账本；`submit`/`evaluate-batch`/`baseline` 显式传 `True`，`scan` 显式传 `False`。DSR 的 N 因此只计入"正式记账过的尝试"，语义上比"含所有 scan"更清晰。

---

## 0. 一句话诊断

评估栈的统计组件（IC/FDR/DSR/PBO/正交性）质量合格、且 IC 有单一事实源守护
（`core/ic_core.py` + `tests/evaluation/test_ic_source_of_truth.py`），
但**协议、Gate、裁决、账本、入口五层之间的接线是断的**：
冻结的评估协议在生产代码中零消费，Gate 语义错位（批级检验塞进单因子管道），
裁决词汇表有 4 套，账本只有一条 CLI 路径在写，评估入口有 7 类。
结果是：**默认配置下单因子评估在结构上几乎不可能得到 PASS，而且没人能说清一个因子
"通过评估"到底意味着什么。**

目标状态一句话：

> **一个协议（protocol/v1.yaml）驱动一条管道（UnifiedEvaluator）产出一种证书
> （FactorCertificate）落一个账本（Ledger）；其余入口要么是这条管道的薄包装，
> 要么明确降级为"无裁决效力"的统计库函数。**

---

## 1. 现状问题清单（按层，附代码证据）

### 1.1 协议层 — 冻结协议是死配置 ★最严重

| # | 问题 | 证据 |
|---|------|------|
| A1 | `load_protocol()` 在生产代码中**零消费**，只有测试读它。`tests/test_protocol_freeze.py` 锁定的是一个没有任何运行时后果的 YAML | `evaluation/protocol/__init__.py:10`；全库 grep `load_protocol` 仅命中 `tests/evaluation/test_eval_protocol_gates.py` |
| A2 | 阈值有 **5 个互不同步的来源**：① `protocol/v1.yaml`；② `statistics/thresholds.py`（`L0_IC_MIN=0.02` 等）；③ 各 Gate 构造器默认值（`gates/dsr_gate.py:20` `DSR_THRESHOLD=0.0`）；④ `UnifiedEvaluator._consolidate` 内联魔数（月度 IC 0.02、通过率 0.4/0.6、`n_fail<=2→WATCH`）；⑤ `evaluation/cli/config.py` 的 `EvaluationConfig` 默认值 | `reporting/unified.py:427-455` |
| A3 | OOS 检验实际参数与协议完全不同：代码默认 `n_train=252d, n_test=63d, 5 splits, embargo=max(horizon,5)d`；协议要求 train≥36m / test 6m / step 6m / embargo 1m、2015 年起 | `reporting/oos_certificate.py:84-85` vs `protocol/v1.yaml: window.walk_forward` |
| A4 | 协议要求的检验**缺 Gate**：中性化 IC（协议 `neutralized_ic.min_ic: 0.015`）没有对应 Gate，`statistics/neutralized_ic.py` 只被 CLI 零散调用；成本模型（协议 `cost` 节）对应的 `evaluation/cost_adjustment.py` **零消费，死代码**；基准 H00906 无默认加载（`benchmark` 参数可选） | gate 注册表 13 个 gate 中无 neutralized/cost：`gates/__init__.py:39-53` |
| A5 | 协议的池定义（ZZ800 PIT、ST/停牌/涨跌停/120 日过滤）无实现挂点：`_load_close` 直接手扫 parquet，**忽略 universe 参数**，只取最近 500 天，无任何过滤 | `reporting/unified.py:292-359` |

### 1.2 Gate 层 — 语义错位与隐式契约

| # | 问题 | 证据 |
|---|------|------|
| B1 | **FDRGate 概念性错误**：把 `factor_panel`（date×symbol 单因子面板，见 `FactorSpec.resolve()` 文档字符串）的**列当作"多个因子"**做 BH 校正。单因子管道下列=股票代码：对数千个 symbol 列各算一次退化的"截面 IC"（单列面板截面相关无定义→NaN→p=1.0）→ 无一存活 → gate 恒失败且计算量巨大。FDR 本质是批级（跨因子）校正，放进单因子 Gate 在概念上就不成立 | `gates/fdr_gate.py:43-64`；`unified_types.py:48`（resolve 返回 date×symbol） |
| B2 | **DSRGate 的 N 失真**：N 取全局 `Ledger().count()`（所有因子、所有池的历史提交总数，cap 2000），但账本只有 `evaluation submit` 一条 CLI 路径在写（见 D2）——N 与"该发现经历了多少次尝试"无关 | `gates/dsr_gate.py:49-52` |
| C1 | **默认单因子评估结构上难以 PASS**：`gates=None` 时实例化全部 13 个注册 Gate（含需要额外数据的 cross_pool/cross_asset/wq/calibration），失败的 gate 一律 `passed=False` 计入 `failure_reasons`，再按 `n_fail==0→PASS, ≤2→WATCH, else FAIL` 判定。FDRGate 恒失败（B1）+ 数据不足的 gate 失败，正常因子默认也会落到 WATCH/FAIL | `reporting/unified.py:78, 163-174, 448-455` |
| C2 | GateResult 只有 `passed: bool`，**无法区分"检验不通过 / 数据不足跳过 / gate 自身异常"**，三者都算失败；gate 也没有 blocking/advisory 之分，一个致命过拟合失败与两个提示性 warning 在裁决里等价 | `unified_types.py`（GateResult 定义）、`reporting/unified.py:167-174` |
| C3 | Gate 之间与证书回填通过 `ctx.cache["quality_gate_raw_result"]` 等**魔法字符串键**隐式耦合，新增 Gate 必须知道协议外的键名约定 | `reporting/unified.py:176-203`、`gates/quality_gate.py:40-48` |
| C4 | `GateRegistry.register` 实例化失败时静默 fallback 用类名注册；`instantiate_all` 吞异常——gate 可能静默丢失，评估"看起来跑完了"但少了检验 | `gates/base.py:47-53, 62-73` |

### 1.3 裁决层 — 词汇表与证书类型分裂

| # | 问题 | 证据 |
|---|------|------|
| D1 | 状态词汇 ≥4 套且未对齐：协议 `PASS/WEAK/FAIL`；`FactorCertificate` 用 `PASS/WATCH/FAIL(+PENDING)`；`QualityGateResult` 用 `PASSED/WARNING/FAILED`；另有 grade `A+…D`。协议里的 WEAK 在代码里不存在 | `protocol/v1.yaml: certificate.levels` vs `unified_types.py:154` |
| D2 | 证书类型 ≥3 个：`unified_types.FactorCertificate`、`cli_commands/evaluation.py:24` 自定义的 `FactorEvaluationCertificate`（编排层重新发明领域对象）、`reporting.OOSCertificate`。同一因子走不同入口得到不可互比的"证书" | `cli_commands/evaluation.py:24-53` |
| D3 | 账本只有 `evaluation submit` 写（`cli_commands/evaluation.py:534-542`）；`evaluate-batch`、`eval run`、`quick_scan`、直接调 `UnifiedEvaluator` 的路径都**不记账**——DSR 的多重检验校正因此失去事实基础 | grep `ledger.append` 全库仅 1 处生产调用 |

### 1.4 数据层 — 评估自带三套私有数据加载

| # | 问题 | 证据 |
|---|------|------|
| E1 | `FactorSpec.resolve()`（**类型模块**）内嵌数据加载：直接 import 外部项目 `quantgpt.data.provider.DataProvider`，硬编码日期 `"2018-01-01", "2026-06-11"` | `unified_types.py:47-77` |
| E2 | `UnifiedEvaluator._load_close` 手扫 `data_cache/.../date=*` parquet，绕过 `data/` 层与 `core/config` 路径常量（违反项目自身规范），忽略 universe，截最近 500 天（与协议 2015 起矛盾） | `reporting/unified.py:292-359` |
| E3 | `evaluation/cli/loader.py` 又是一套独立加载。评估栈至少 3 套数据加载逻辑，池过滤、复权、对齐规则各自为政 | `evaluation/cli/loader.py` |

### 1.5 入口层 — 7 类评估入口，裁决效力不明

| # | 入口 | 走什么 | 出什么 | 记账? |
|---|------|--------|--------|:----:|
| 1 | `analysis-v2 evaluation submit` | UnifiedEvaluator（全 gate） | FactorCertificate + 账本 | ✅ |
| 2 | `analysis-v2 evaluation evaluate-batch / scan / baseline` | UnifiedEvaluator | 自定义 FactorEvaluationCertificate | ❌ |
| 3 | `analysis-v2 eval run / html-report / tear-sheet / dedup` | `evaluation/cli/EvaluationEngine`（独立的 discovery/loader/engine/reporter 管道 + 自有 YAML 配置） | 报告 CSV/HTML | ❌ |
| 4 | `FactorEval` 门面（`evaluation/unified/evaluator.py`） | 直接调统计函数 | 裸数值 | ❌ |
| 5 | `fast_batch_evaluator` | fast_ic 预筛 | CSV | ❌ |
| 6 | factors/ 内部自评（`independent_alpha_eval.py`、`run_validation.py`） | 自有逻辑 | 各自格式 | ❌ |
| 7 | `scripts/` 下 **44 个** eval_*/assess_* 一次性脚本（共 313 个脚本） | 各自为政 | 各自格式 | ❌ |

两个都叫"unified"的模块并存（`evaluation/unified/` = FactorEval 统计门面；
`evaluation/reporting/unified.py` = UnifiedEvaluator 管道），命名本身就在制造混乱。

### 1.6 值得保留的资产（不要动）

- `core/ic_core.py` 单一 IC 事实源 + AST 架构守护测试——**这是全栈接线最正确的一处，
  本设计的做法就是把这个模式推广到协议和裁决**。
- `Ledger` 哈希链设计（append-only + chain verify）。
- Gate ABC + GateRegistry 插件化方向。
- statistics/ 纯函数统计模块本体（fdr/dsr/pbo/neutralized_ic/orthogonality）。
- statistics 不依赖 reporting 的分层规则。

---

## 2. 目标架构

```
                    protocol/v1.yaml  ←—— tests/test_protocol_freeze.py（锁值）
                          │ load_protocol()          + test_protocol_is_wired（锁接线，新增）
                          ▼
                UnifiedConfig.from_protocol()        ←—— 唯一配置入口
                          │
        ┌─────────────────┴──────────────────┐
        ▼                                    ▼
  EvalDataLoader（唯一加载器）          Gate 实例化（阈值全部来自协议）
  池过滤：PIT/ST/停牌/涨跌停/120d       ├─ FactorGate（单因子）: quality, oos,
        │                              │   neutralized_ic*, cost*, regime,
        ▼                              │   calendar, adversarial, anti_overfit
  UnifiedEvaluator.evaluate(spec)      └─ BatchGate（批级）: fdr, dsr, orthogonality
        │                                  （只在 evaluate_batch 后置阶段跑）
        ▼
  FactorCertificate（唯一证书；状态 PASS/WEAK/FAIL/SKIP）
        │
        ▼
  Ledger.append(...)  ←—— 管道内强制记账（不再依赖 CLI 记得调用）
        │
        ▼
  champions / 报告 / 监控（消费证书，不再各自裁决）

  * = 新增的协议要求 Gate（包装既有 statistics 纯函数，无新统计逻辑）
```

三条不变式（各配一个架构守护测试，仿照 `test_ic_source_of_truth.py`）：

1. **阈值只有一个来源**：evaluation/ 内除协议加载器外不得出现裁决阈值字面量。
2. **裁决只有一个词汇表**：`PASS/WEAK/FAIL/SKIP`，只在 `_consolidate` 一处产生。
3. **完整评估必记账**：产出 FactorCertificate 的路径必然 append 账本
   （screening 类入口打 `kind="screening"` 标记，不计入 DSR 的 N）。

---

## 3. 实施计划（5 个阶段，每步可独立验收）

### Phase 1 — 协议接线（先让冻结协议活过来）

| 步骤 | 内容 | 验收 |
|------|------|------|
| 1.1 | `UnifiedConfig.from_protocol(version="v1")`：解析 v1.yaml → gate 配置 dict、consolidate 阈值、periods、窗口参数。`UnifiedEvaluator(config=None)` 默认走此路径 | 单测：默认构造的 evaluator，每个 gate 的阈值 == yaml 值 |
| 1.2 | 各 Gate 构造器**删除数值默认**（阈值必须显式注入，缺失即 raise）；`_consolidate` 的 0.02/0.4/0.6 魔数改从 config 读 | grep 守护测试：gates/*.py 无阈值字面量 |
| 1.3 | 新增 `tests/evaluation/test_protocol_is_wired.py`：构造默认 evaluator，断言运行时参数与协议逐项一致（这才是有意义的冻结） | 测试通过；改 yaml 任意值 → 该测试与 freeze 测试同时挂 |
| 1.4 | OOS gate 参数从协议 `window.walk_forward` 注入（月→交易日换算放在 from_protocol） | 同 1.3 |

### Phase 2 — Gate 语义修正

| 步骤 | 内容 | 验收 |
|------|------|------|
| 2.1 | `GateResult` 增加 `status: PASSED/FAILED/SKIPPED/ERROR` 与 `severity: blocking/advisory`（`passed` 保留为兼容属性） | 既有测试不挂；新增语义测试 |
| 2.2 | Gate 分两类：`FactorGate` / `BatchGate`（类属性 `scope`）。**FDRGate、DSRGate、正交性移出单因子管道**，改为 `evaluate_batch` 的后置批级步骤：批内全部因子的 IC p 值一起做 BHY，结果写回各证书 | 单因子 evaluate() 不再出现 FDR 恒败；批量路径 FDR 输入 = 因子数而非股票数 |
| 2.3 | DSRGate 的 N 改为显式来源：`n_trials = ledger.count(kind="submission")`，evidence 里记录 N 及其来源；screening 不计数 | 单测：submit 两次后 N=2 |
| 2.4 | 废除 `ctx.cache` 魔法键回填：原始结果放 `GateResult.payload`（typed），`UnifiedEvaluator` Step 3 从 `cert.gates[...]` 读 | grep 守护：reporting/unified.py 无 `ctx.cache[` 字符串键 |
| 2.5 | 数据不足 → `SKIPPED`（不计失败）；gate 抛异常 → `ERROR`（计失败但单独列出）；`GateRegistry.instantiate_all` 不再吞异常，失败即 raise | 缺数据场景单测：quality 通过、cross_pool SKIPPED → 总裁决不受影响 |
| 2.6 | 补协议缺失 Gate（只包装既有纯函数）：`NeutralizedICGate`（包 `statistics/neutralized_ic.py`，blocking）、`CostGate`（包 `cost_adjustment.py`，advisory 起步）——消灭 cost_adjustment 死代码 | 两个 gate 注册且阈值来自协议 |

### Phase 3 — 裁决统一

| 步骤 | 内容 | 验收 |
|------|------|------|
| 3.1 | 词汇表统一为协议的 `PASS/WEAK/FAIL`（+`SKIP`）：`WATCH→WEAK` 迁移；`QualityGateResult` 的 PASSED/WARNING/FAILED 仅限内部，出 gate 边界即映射 | grep 守护：evaluation/ 内 "WATCH" 零命中 |
| 3.2 | 裁决规则改为 severity 驱动：任一 blocking FAILED → FAIL；仅 advisory FAILED → WEAK；全过 → PASS。删除 `n_fail<=2` 计数式裁决 | 语义测试矩阵（blocking×advisory 组合） |
| 3.3 | 删除 `cli_commands/evaluation.py` 的 `FactorEvaluationCertificate`，全部改用 `unified_types.FactorCertificate` | mypy + 既有 CLI 测试通过 |
| 3.4 | 记账下沉进管道：`UnifiedEvaluator.evaluate()` 末尾 append（entry kind 区分 submission/screening）；CLI submit 不再自己写账本 | 不变式 3 的守护测试 |

### Phase 4 — 入口收敛

| 步骤 | 内容 | 验收 |
|------|------|------|
| 4.1 | 数据加载收敛为一个 `EvalDataLoader`：实现协议池过滤（PIT/ST/停牌/涨跌停/min_trading_days）；`FactorSpec.resolve()` 只做表达式解析，不再加载数据；删除对 quantgpt DataProvider 的依赖与硬编码日期 | unified_types.py 无 IO import；loader 单测 |
| 4.2 | `evaluation/cli/EvaluationEngine` 的评估核心改调 UnifiedEvaluator（保留其并行调度与报告能力）；`FactorEval` 门面保留但文档明确"纯统计、无裁决效力"；`evaluation/unified/` 改名或并入 statistics，消除双 unified | eval run 与 evaluation submit 对同一因子给出一致数值 |
| 4.3 | 入口收敛为三个语义：`submit`（单因子，记账出证书）/ `evaluate-batch`（批量+批级 gate）/ `scan`（探索，无证据效力，输出带水印）。其余 CLI 子命令映射到这三者或标记 deprecated | `--help` 层级清晰；deprecated 告警 |
| 4.4 | scripts/ 的 44 个 eval 脚本冻结：不再新增（守护测试拦 `scripts/eval_*.py` 新文件）；存量按 CLAUDE.md scripts 治理规范归档/删除 | CI 守护生效 |

### Phase 5 — 锁定与文档

| 步骤 | 内容 | 验收 |
|------|------|------|
| 5.1 | 三个不变式的 AST/grep 架构守护测试落地（阈值单源、词汇单源、评估必记账） | tests 全绿 |
| 5.2 | `evaluation/README.md` 重写为单管道图 + "哪个入口有什么效力"对照表；`docs/plans/plan_20260702_freeze_baseline.md` 勾掉对应项 | 文档与代码一致 |

### 依赖关系与排序原则

- Phase 1 是一切的前提（协议不接线，后面改阈值就是继续制造第 6 个来源）。
- Phase 2.2（FDR/DSR 移批级）是唯一改变评估**结论语义**的步骤，需要在 PR 里
  单独说明；其余步骤都是接线/收敛，不改变统计口径。
- 全程不新增统计功能——所有"新 Gate"只是包装既有纯函数。
- 每个 Phase 结束跑 `pytest tests/evaluation tests/test_protocol_freeze.py`，
  且 mypy/ruff 通过后才进入下一 Phase。

---

## 4. 明确不做的事

- ❌ 不新增任何统计方法/新 gate 逻辑（协议已覆盖的检验以外）。
- ❌ 不动 `core/ic_core.py` 及其守护测试。
- ❌ 不做因子合并/去重（另行处理）。
- ❌ 不依赖真实数据——本计划所有验收标准均可用合成面板（既有 tests/evaluation
  的 fixture 模式）验证。
