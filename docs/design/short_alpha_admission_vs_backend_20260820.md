# short-alpha-admission 与目标 Alpha 后端的差距分析

> ⚠️ **2026-09-01 更新**：本文描述的是**组合构建/产品化**方向的目标。
> 按 [ADR-0014](../adr/0014-single-strategy-scope.md)，`analysis_v2` 的定位已
> 收敛为**单策略研究平台**（因子 → 分数 → 权重 → 收益）。本文的目标现在属于
> `portfolio_lab/`（待迁出的独立项目），不再是 `analysis_v2` 的目标。

> **状态**: 分析 | **类别**: 跨项目 | **日期**: 2026-08-20
> **对象**: `yuping322/short-alpha-admission` @ `72628d9`（287 个 py 文件 + 74 个扩展 py，98 个测试文件，104 张 Strategy Card）
> **对照**: `alpha_backend_detailed_design_20260820.md` 定义的目标后端
> **方法**: 直接读代码，不依赖 `analysis_v2_to_short_alpha_贡献清单.md` 的二手描述
> **结论先行**: 两者**不是同一层东西**。它是治理层，目标后端是生产层。但它在执行仿真与成本拆解上**反超了 analysis_v2**。

---

## 1. 这个项目实际是什么

README 第一句写得很清楚：

> 本项目负责把外部研究候选转换成可审计的短周期策略准入证据：统一 Strategy Card、PIT 数据约束、可成交模拟、Holdout/Lockbox、组合边际贡献、人工复核和 forward paper 生命周期。
> **它不是因子挖掘器、通用回测框架或实盘交易系统。**

它的主流程是**策略准入**，不是 alpha 生产：

```
外部研究候选 → Preflight → Strategy Card 注册 → signal_board
  → PIT/known-time 校验 → 可交易性过滤 → 执行 + 批次会计 → daily_strategy_pnl
  → 五个评审板（单策略/Gate/重叠/风格归因/组合边际）
  → Decision Engine（OK / REJECT / NO_DECISION）→ forward paper 观察
```

**架构纪律很强**，与 analysis_v2 是同一水准甚至更细：
- **三阶段状态分离**：`preflight_status` / `run_status` / `review_status` 三套字段，明确禁止用一个通用 `status` 同时表示"能否开始""是否跑完""结果好坏"；
- **核心冻结 + 扩展演进**：`src/short_alpha_admission/`（稳定核心）与 `extensions/`（策略、数据源、Card、profile）双项目拆分，新增策略不得修改核心；
- **契约层**：`contracts/` 明确"不得读文件或调外部服务"；
- **schema 版本化**：`signal_board/1.1`、`daily_pnl/1.0` 等 8 份 schema 文档，字段级约束；
- **依赖锁定**：不 editable-install 相邻的 analysis_v2，而是锁 wheel + commit + sha256（`dependency/analysis_v2.lock.yaml`），并在 `integrations/analysis_v2_bridge.py` 里包一层 adapter。

---

## 2. 按七个组件契约逐项对照

用落地方案 §9 定义的七个契约做对照，这是最公平的比法。

| 契约 | 目标后端 | short-alpha-admission | 差距性质 |
|---|---|---|---|
| **C1 Panel** | `date × symbol` 宽表 | **长表** `(stock_code, trade_date)` 行式 | 形状不同，可无损转换 |
| **C2 Provider** | 四个 as-of Provider | `market_data/provider.py` + `data/catalog.py` + `data/pit.py` | **有对应物**，且 PIT 校验更严（`known_at` / `decision_at` 双时间戳） |
| **C3 ScorePanel** | date×symbol 打分 | `signal_board` 的 `score` / `rank_pct` / `target_weight` | **有对应物**，但是**事件式**（每行 = 一次进场决策 + `hold_days`） |
| **C4 RiskModel** | `(B, Σf, Δ)` | **无**。全仓库无 covariance / barra / 风险模型代码，依赖只有 numpy/pandas/pyarrow/pyyaml/scipy | 完全缺失 |
| **C5 ConstraintSet** | 声明式可行域 | `control/allocation.py` 只有**配置态的基础权重 + 硬上限**，无组合级约束 | 完全缺失 |
| **C6 Weights** | 组合级 date×symbol 权重矩阵 | **信号级** `target_weight ∈ [0,1]`，`side` 仅支持 `long/flat`（明确写着"第一版不支持 short"） | 模型不同（见 §4） |
| **C7 ExecutionResult** | `(gross, net, cost, turnover, executed_weights)` | `daily_pnl` schema：**gross / commission / tax / impact / net 四分项 + capital_usage + fill_ratio + requested/filled notional + active_tranches** | **它更完整** |

**一句话**：C2/C3/C7 它都有且部分更强；C4/C5 完全没有；C1/C6 是模型差异而非缺失。

---

## 3. 它明显强于 analysis_v2 的三块能力

这是本次分析最重要的发现，且恰好落在我此前标记为 analysis_v2 缺口的地方（G5 / F2 / F3 / F4）。

### 3.1 执行仿真（`execution/simulator.py`）

| 能力 | short-alpha-admission | analysis_v2 |
|---|---|---|
| 滑点模型 | **按 ADV 流动性百分位分档**：≥0.9 → 15bp，≥0.7 → 25bp，≥0.5 → 35bp，≥0.3 → 50bp，其余 80bp | 常数 5bp |
| 容量约束 | `participation_rate` + 按流动性**自适应最小成交额**（百分位 <0.3 时要求 2 倍、<0.5 时 1.5 倍） | 无 |
| 涨跌停 | `entry_limit_up_locked` / `entry_limit_down_locked` 判定并阻断建仓 | 判定函数存在但**未接入执行核心** |
| 停牌 | `entry_is_suspended` 阻断 | 未接入 |
| 开盘跳空 | `max_open_gap=0.07` 过滤 | 无 |
| 进场模型 | 6 种（`next_open` / `next_vwap` / `next_close` / `same_day_open` / `same_day_auction` / `same_day_intraday`） | 只有 `execution_lag` 整数 |
| 整手 | `lot_size=100` | 无 |
| 止损 | `stop_loss_pct` + `trailing_stop_pct`，退出时还检查可交易性 | 有独立模块但未与执行统一 |
| 防未来函数 | ADV20 显式 `shift(1)`，截面百分位只用当日可观测证券，代码里有注释说明为什么不用全样本百分位 | — |

### 3.2 成本拆解（`daily_pnl` schema）

它把成本拆成 `commission_return` / `tax_return` / `impact_return` 三项独立落盘，外加 `fill_ratio`、`requested_notional` vs `filled_notional`、`capital_usage`。

analysis_v2 的 `apply_costs` 只输出**一个合并的 cost 序列**。

在 30–150 倍换手谱系下，合并成一个数就看不出成本结构问题出在哪——这正是详细设计 §5 要求四分项拆解的原因，而 short-alpha 已经做到了。

### 3.3 证据链与治理

| 能力 | short-alpha-admission | analysis_v2 |
|---|---|---|
| PIT 双时间戳 | `known_at`（最晚特征可知时间）+ `decision_at`（决策生成时间），schema 强制非空 | 有 lookahead 审计，但无逐信号时间戳 |
| 数据可信度分级 | `source_quality` 六级：external_unverified → proxy → external_research → import_validated → admission_validated → paper_observed | 无 |
| 运行溯源 | `run_id` 进主键，`adapter_name` + `adapter_version`（代码 SHA） | 有 compute_tracker 但不入主键 |
| Holdout/Lockbox | 145 个文件涉及，`period_label` ∈ research/validation/lockbox 写进 daily_pnl 主键 | 有 OOS gate，无 lockbox 制度 |
| 多重检验治理 | `trial_census` schema——记录同一经济假设下的搜索/变体家族（`experiment_family` / `experiment_id`） | 有 FDR，但无试验计数台账 |
| 决策引擎 | `decision_table` fail-closed，输出 OK / REJECT / **NO_DECISION**（三态而非二态） | 有 oos_deploy_gate，二态 |
| 缺陷登记 | `defect_tags` 写进 signal_board，策略已知缺点跟随信号流转 | 无 |

**`NO_DECISION` 这个三态设计值得直接借鉴**——"证据不足以判断"与"判断为拒绝"是两件事，混为一谈会导致策略被误杀或被误放。

---

## 4. 根本性差异：事件/批次模型 vs 目标组合模型

这一条决定了**它不能演化成指增后端**，必须讲清楚。

| | short-alpha-admission | 目标 Alpha 后端 |
|---|---|---|
| 组合的定义 | 一系列**进场事件**，每个事件带 `hold_days`，到期自动退出；持仓 = 所有未到期批次的叠加 | 每日一个**目标权重向量**，调仓 = 目标与现状的差 |
| 主键 | `run_id + strategy_id + version + signal_date + stock_code + signal_instance` | `date × symbol` |
| 权重语义 | `target_weight` 是**该信号在策略内部的权重** | `w` 是**组合中的绝对权重** |
| 会计 | 批次会计（tranche accounting），`active_tranches` | 权重矩阵差分 |
| 换手 | 由进出场事件自然产生 | 由目标权重变化产生，**可被优化器直接约束** |
| 风险控制 | 事后评审（重叠度、风格归因、组合边际贡献） | **事前约束**（优化器可行域） |
| 方向 | `side ∈ {long, flat}`，明确不支持 short | 需支持多空（CTA/中性） |

**这是两种正统的组合构造范式**，各有适用场景：事件/批次模型适合短周期、事件驱动、离散进出场的策略（涨停、龙虎榜、PEAD 这类，正是它那 104 张 Card 的内容）；目标组合模型适合指增、中性这类持续持仓、需要相对基准约束的策略。

**推论**：想在 short-alpha-admission 上加优化器做指增，等于把它的核心数据模型换掉——那不是扩展，是重写。反过来也一样。

---

## 5. 差距量化：作为 Alpha 后端还差多少

按详细设计文档的五个阶段对照：

| 阶段 | 目标后端要求 | short-alpha 现状 | 差距 |
|---|---|---|---|
| **P1** Provider 层 | 四个 as-of Provider + PIT 落库 | MarketDataProvider + catalog + PIT 校验齐备；**但无指数成分权重**（`成分/index_weight` 仅 3 个文件命中，均为策略卡文本） | **小**——框架在，缺基准侧数据 |
| **P2** 风险模型 | `(B, Σf, Δ)` 三步流水线 | **完全没有**。无 barra、无 covariance，依赖里没有相关库 | **全部** |
| **P3** 组合构建 | ConstraintSet + QP | 只有配置态基础权重 + 硬上限；无 cvxpy | **全部** |
| **P4** 成本与可交易 | 四分项拆解 + 冲击成本 + 涨跌停接线 | **已完成且更强** | **反超** |
| **P5** 归因与诊断 | 多期链接 + Pure Alpha + 结构诊断 | 有 `review/style.py` 风格归因（"当共享面板有字段时"，较简）、`review/combination.py` 组合边际贡献与 crash 重叠、`review/execution_quality.py` | **中**——评审视角有，但缺基于风险模型的多期归因链 |

**结论**：作为 alpha 生产后端，它缺 P2 与 P3 两整层（正是目标后端最核心的两层），P1 缺基准数据，P5 部分具备，**P4 反超**。

换个说法：**它和目标后端在 C4/C5 上是 0 与 1 的差距，在 C7 上是 1 与 0.5 的差距——方向相反。**

---

## 6. 正确的关系：不是二选一，是两层

```
┌─────────────────────────────────────────────────────────┐
│  生产层（analysis_v2 + 目标后端）                          │
│  因子 → 打分 → 风险模型 → 优化器 → 权重 → 执行 → 归因      │
│  产出：一条可运行的产品线                                   │
└───────────────────────┬─────────────────────────────────┘
                        │  策略/信号作为候选提交
                        ↓
┌─────────────────────────────────────────────────────────┐
│  治理层（short-alpha-admission）                          │
│  Card 注册 → PIT 校验 → 可成交模拟 → 评审板 → 决策 → paper │
│  产出：这条策略能不能上、上多少                              │
└─────────────────────────────────────────────────────────┘
```

两者已有一座桥：`vendor/analysis_v2/analysis_v2-2.0.1-py3-none-any.whl` + `analysis_v2.integrations.short_alpha` API 1.0，锁 commit `befafac` + sha256，`extensions/.../integrations/analysis_v2_bridge.py` 做 adapter。**这个依赖方式设计得很正确**（锁 artifact 而非锁目录），应当保持。

### 6.1 应该从 short-alpha 回流到 analysis_v2 的（优先级排序）

| # | 内容 | 对应 analysis_v2 缺口 | 说明 |
|---|---|---|---|
| 1 | **ADV 百分位分档滑点** | G5 / F4 | 直接可移植，比常数 5bp 强一个量级 |
| 2 | **成本四分项拆解** | G5 | 详细设计 §5 已按此规划，可直接对齐 schema |
| 3 | **涨跌停/停牌/跳空接入执行** | F2 | analysis_v2 判定函数已有，缺的正是这套接线逻辑 |
| 4 | **`known_at` / `decision_at` 双时间戳** | A4/A5 的 PIT 严谨性 | 比事后 lookahead 审计更早发现问题 |
| 5 | **`NO_DECISION` 三态决策** | B8 因子/策略治理 | `oos_deploy_gate` 可直接升级为三态 |
| 6 | **trial_census 多重检验台账** | B8 | 与既有 FDR 互补——FDR 管统计，台账管流程 |
| 7 | **schema 版本化 + run_id 入主键** | 全局 | analysis_v2 的 `core/contracts.py` 有 validator 但无版本号与溯源主键 |

### 6.2 应该从 analysis_v2 流向 short-alpha 的

| # | 内容 | 说明 |
|---|---|---|
| 1 | 因子库与表达式引擎 | 当前 short-alpha 在扩展包内自算因子，重复劳动 |
| 2 | 风险模型（P2 建成后） | 它的 `review/style.py` 风格归因目前很简，有了 `(B,Σf,Δ)` 可大幅加强 |
| 3 | 拥挤度 / 因子相关性 | `scoring/crowding` 与 `core/factor_correlation` 可服务它的重叠度评审 |

---

## 7. 结论

1. **定位不同**：short-alpha-admission 是**短周期策略的准入治理系统**，目标后端是**指增类 alpha 的生产系统**。两者是上下两层，不是同一件事的两个版本。
2. **作为 alpha 后端的差距**：缺 P2（风险模型）与 P3（组合构建）两整层——恰是目标后端最核心的两层；P1 缺基准成分数据。
3. **但它在 P4 反超**：执行仿真与成本拆解比 analysis_v2 成熟得多，且正好覆盖 analysis_v2 差距清单里的 G5/F2/F3/F4。
4. **不要试图把它改造成指增后端**：它的事件/批次组合模型与目标组合模型是两种范式，替换等于重写。
5. **正确做法**：（a）把 §6.1 那七项从 short-alpha 回流到 analysis_v2，优先前三项；（b）目标后端在 analysis_v2 内按详细设计建；（c）建成后，用 short-alpha 的治理框架管准入——现有的 vendor wheel 桥保持不变。
6. **一个额外收获**：这个项目的三阶段状态分离、核心/扩展双项目、schema 版本化、依赖锁 artifact——这几条架构做法比 analysis_v2 更成熟，值得反向借鉴到 analysis_v2 的架构约束里。
